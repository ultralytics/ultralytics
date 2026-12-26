# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
import traceback
from functools import partial
from html import escape
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, quote, unquote, urlsplit

import numpy as np
from PIL import Image, ImageOps

from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils import LOGGER, TORCH_VERSION
from ultralytics.utils.torch_utils import TORCH_2_4, select_device

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Avoid OpenMP conflict on some systems


class VisualAISearch:
    """A semantic image search system using CLIP embeddings and cosine similarity for image retrieval.

    This class leverages OpenAI's CLIP for generating image and text embeddings and NumPy cosine similarity for fast
    similarity-based retrieval. It aligns image and text embeddings in a shared semantic space, enabling users to search
    large collections of images using natural language queries with high accuracy and speed.

    Attributes:
        device (torch.device): Computation device selected from the `device` argument.
        data_dir (Path): Path object for the image directory.
        model: Loaded CLIP model.
        index (np.ndarray): L2-normalized image embeddings used for cosine similarity search.
        image_paths (list[str]): Image file names, aligned with the rows of `index`.

    Methods:
        extract_image_feature: Extract CLIP embedding from an image.
        extract_text_feature: Extract CLIP embedding from text.
        load_or_build_index: Build the embedding index from the images in the data directory.
        search: Perform semantic search for similar images.

    Examples:
        Initialize and search for images
        >>> searcher = VisualAISearch(data="path/to/images", device="cuda")
        >>> results = searcher.search("a cat sitting on a chair", k=10)
    """

    def __init__(self, data: str = "images", device: str | None = "cpu") -> None:
        """Initialize the VisualAISearch class with the embedding index and CLIP model.

        Args:
            data (str): Image directory to index and search, downloaded from Ultralytics assets if missing.
            device (str | None): Device used for CLIP inference (e.g. 'cpu', 'cuda', '0'), or None to auto-select.

        Raises:
            AssertionError: If the installed torch version is older than 2.4.
        """
        assert TORCH_2_4, f"VisualAISearch requires torch>=2.4 (found torch=={TORCH_VERSION})"
        from ultralytics.nn.text_model import build_text_model

        self.data_dir = Path(data)
        self.device = select_device(device)

        if not self.data_dir.exists():
            from ultralytics.utils import ASSETS_URL

            LOGGER.warning(f"{self.data_dir} not found. Downloading images.zip from {ASSETS_URL}/images.zip")
            from ultralytics.utils.downloads import safe_download

            safe_download(url=f"{ASSETS_URL}/images.zip", unzip=True, retry=3)
            self.data_dir = Path("images")

        self.model = build_text_model("clip:ViT-B/32", device=self.device)
        self.load_or_build_index()

    def extract_image_feature(self, path: Path) -> np.ndarray:
        """Extract CLIP image embedding with shape (1, D) from the given image path."""
        return self.model.encode_image(ImageOps.exif_transpose(Image.open(path))).detach().cpu().numpy()

    def extract_text_feature(self, text: str) -> np.ndarray:
        """Extract CLIP text embedding with shape (1, D) from the given text query."""
        return self.model.encode_text(self.model.tokenize([text])).detach().cpu().numpy()

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        """L2-normalize each row of `x` so inner products equal cosine similarity.

        Args:
            x (np.ndarray): Feature array of shape (N, D).

        Returns:
            (np.ndarray): Row-wise L2-normalized array with the same shape as the input.
        """
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def load_or_build_index(self) -> None:
        """Build the image embedding index from the image directory.

        Extracts CLIP features from all images in the data directory and L2-normalizes them.

        Raises:
            RuntimeError: If no image embeddings could be generated from the data directory.
        """
        LOGGER.info("Building embeddings from images...")
        vectors = []  # List to store feature vectors of images
        self.image_paths = []

        # Iterate over all image files in the data directory
        for file in self.data_dir.iterdir():
            # Skip files that are not valid image formats
            if file.suffix.lower().lstrip(".") not in IMG_FORMATS:
                continue
            try:
                # Extract feature vector for the image and add to the list
                vectors.append(self.extract_image_feature(file))
                self.image_paths.append(file.name)  # Store the corresponding image name
            except Exception as e:
                LOGGER.warning(f"Skipping {file.name}: {e}")

        # If no vectors were successfully created, raise an error
        if not vectors:
            raise RuntimeError("No image embeddings could be generated.")

        vectors = np.vstack(vectors).astype("float32")  # Stack all vectors into a NumPy array and convert to float32
        self.index = self._normalize(vectors)  # L2-normalize so inner product equals cosine similarity

        LOGGER.info(f"Indexed {len(self.image_paths)} images.")

    def search(self, query: str, k: int = 30, similarity_thresh: float = 0.1) -> list[str]:
        """Return top-k semantically similar images to the given query.

        Args:
            query (str): Natural language text query to search for.
            k (int, optional): Maximum number of results to return.
            similarity_thresh (float, optional): Minimum similarity threshold for filtering results.

        Returns:
            (list[str]): Image filenames with similarity >= `similarity_thresh`, ranked by descending similarity.

        Examples:
            Search for images matching a query
            >>> searcher = VisualAISearch(data="images")
            >>> results = searcher.search("red car", k=5, similarity_thresh=0.2)
        """
        text_feat = self._normalize(self.extract_text_feature(query).astype("float32"))
        scores = self.index @ text_feat[0]  # cosine similarity (embeddings are L2-normalized)
        top_k = np.argsort(scores)[::-1][: max(k, 0)]
        results = [(self.image_paths[i], float(scores[i])) for i in top_k if scores[i] >= similarity_thresh]
        results.sort(key=lambda x: x[1], reverse=True)

        LOGGER.info("\nRanked Results:")
        for name, score in results:
            LOGGER.info(f"  - {name} | Similarity: {score:.4f}")

        return [r[0] for r in results]

    def __call__(self, query: str) -> list[str]:
        """Search for images matching `query` using the default `search` arguments."""
        return self.search(query)


class SearchApp:
    """A web interface for semantic image search with natural language queries.

    This class provides a clean, responsive frontend that enables users to input natural language queries and instantly
    view the most relevant images retrieved from the indexed database.

    Attributes:
        searcher (VisualAISearch): Instance of the VisualAISearch class.
        template (Template): HTML page template.

    Methods:
        index: Render the search page with the results of a query.
        run: Start the web application on http://127.0.0.1:5000.

    Examples:
        Start a search application
        >>> app = SearchApp(data="path/to/images", device="cuda")
        >>> app.run(debug=True)
    """

    def __init__(self, data: str = "images", device: str | None = None) -> None:
        """Initialize the SearchApp with VisualAISearch backend.

        Args:
            data (str): Path to directory containing images to index and search.
            device (str | None): Device used for CLIP inference (e.g. 'cpu', 'cuda', '0'), or None to auto-select.
        """
        self.searcher = VisualAISearch(data=data, device=device)
        self.template = Template(
            (Path(__file__).parent / "templates/similarity-search.html").read_text(encoding="utf-8")
        )

    def index(self, query: str = "") -> str:
        """Return the search page HTML, with ranked result images if a query is given."""
        results = self.searcher(query) if query else []
        cards = (f'<div class="card"><img src="/images/{quote(r)}" alt="Result Image" /></div>' for r in results)
        return self.template.substitute(
            query=escape(query), hidden="" if results else "hidden", results="\n      ".join(cards)
        )

    def run(self, debug: bool = False) -> None:
        """Serve the web application on http://127.0.0.1:5000 until interrupted.

        Args:
            debug (bool): Show the traceback in the browser when a search fails.
        """
        app, images = self, frozenset(self.searcher.image_paths)

        class Handler(SimpleHTTPRequestHandler):
            """Serve the search page and the indexed images."""

            def send_page(self, query: str = "") -> BytesIO | None:
                """Send the response headers and return the page body, or send a 500 response if the search fails."""
                try:
                    page = app.index(query).encode()
                except Exception:
                    LOGGER.exception("Search failed")
                    return self.send_error(500, explain=traceback.format_exc() if debug else None)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                return BytesIO(page)

            def send_head(self):
                """Send the response headers of GET and HEAD requests and return the body to copy."""
                path = unquote(urlsplit(self.path).path)
                if path == "/":
                    return self.send_page()
                # Only indexed file names are served, so no other path can be reached
                if path.startswith("/images/") and path[len("/images/") :] in images:
                    self.path = quote(path[len("/images") :])
                    return super().send_head()
                self.send_error(404)

            def do_POST(self) -> None:
                """Answer a submitted search form."""
                form = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
                if page := self.send_page(form.get("query", [""])[0].strip()):
                    self.copyfile(page, self.wfile)

        handler = partial(Handler, directory=str(self.searcher.data_dir))
        with ThreadingHTTPServer(("127.0.0.1", 5000), handler) as server:
            LOGGER.info("Running on http://127.0.0.1:5000 (press CTRL+C to quit)")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
