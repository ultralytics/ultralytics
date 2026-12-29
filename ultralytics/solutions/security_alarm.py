# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from contextlib import contextmanager
from typing import Any

from ultralytics.solutions.solutions import BaseSolution, SolutionAnnotator, SolutionResults
from ultralytics.utils import LOGGER
from ultralytics.utils.plotting import colors


class SecurityAlarm(BaseSolution):
    """A class to manage security alarm functionalities for real-time monitoring.

    This class extends the BaseSolution class and provides features to monitor objects in a frame, send email
    notifications when specific thresholds are exceeded for total detections, and annotate the output frame for
    visualization.

    Attributes:
        email_sent (bool): Flag to track if an email has already been sent for the current event.
        records (int): Threshold for the number of detected objects to trigger an alert.
        to_email (str): Recipient's email address for alerts.
        from_email (str): Sender's email address for alerts.

    Methods:
        authenticate: Set up email server authentication for sending alerts.
        send_email: Send an email notification with details and an image attachment.
        process: Monitor the frame, process detections, and trigger alerts if thresholds are crossed.

    Examples:
        >>> security = SecurityAlarm()
        >>> security.authenticate("abc@gmail.com", "1111222233334444", "xyz@gmail.com")
        >>> frame = cv2.imread("frame.jpg")
        >>> results = security.process(frame)
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the SecurityAlarm class with parameters for real-time object monitoring.

        Args:
            **kwargs (Any): Additional keyword arguments passed to the parent class.
        """
        kwargs.setdefault("tracker", None)  # use every per-frame detection unless a tracker is requested
        super().__init__(**kwargs)
        self.email_sent = False
        self.records = self.CFG["records"]
        self.to_email = ""
        self.from_email = ""
        self._password = ""

    @staticmethod
    @contextmanager
    def _connect(from_email: str, password: str):
        """Yield a logged-in SMTP connection that is closed on exit."""
        import smtplib

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
            server.starttls()
            server.login(from_email, password)
            yield server

    def authenticate(self, from_email: str, password: str, to_email: str) -> None:
        """Authenticate the email server for sending alert notifications.

        This method logs in to the SMTP server to check the provided credentials, then stores them for sending alerts.

        Args:
            from_email (str): Sender's email address.
            password (str): Password for the sender's email account.
            to_email (str): Recipient's email address.

        Examples:
            >>> alarm = SecurityAlarm()
            >>> alarm.authenticate("sender@example.com", "password123", "recipient@example.com")
        """
        with self._connect(from_email, password):
            pass
        self.to_email = to_email
        self.from_email = from_email
        self._password = password

    def send_email(self, im0, records: int = 5) -> None:
        """Send an email notification with an image attachment indicating the number of objects detected.

        This method encodes the input image, composes the email message with details about the detection, and sends it
        to the specified recipient.

        Args:
            im0 (np.ndarray): The input image or frame to be attached to the email.
            records (int, optional): The number of detected objects to be included in the email message.

        Examples:
            >>> alarm = SecurityAlarm()
            >>> frame = cv2.imread("path/to/image.jpg")
            >>> alarm.send_email(frame, records=10)
        """
        from email.mime.image import MIMEImage
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText

        import cv2

        img_bytes = cv2.imencode(".jpg", im0)[1].tobytes()  # Encode the image as JPEG

        # Create the email
        message = MIMEMultipart()
        message["From"] = self.from_email
        message["To"] = self.to_email
        message["Subject"] = "Security Alert"

        # Add the text message body
        message_body = f"Ultralytics alert: {records} object(s) detected."
        message.attach(MIMEText(message_body))

        # Attach the image
        image_attachment = MIMEImage(img_bytes, name="ultralytics.jpg")
        message.attach(image_attachment)

        # Send the email
        try:
            with self._connect(self.from_email, self._password) as server:
                server.send_message(message)
                self.email_sent = True  # set before closing, as a failed close must not resend the email
                LOGGER.info("Email sent successfully!")
        except Exception as e:
            LOGGER.error(f"Failed to send email: {e}")

    def process(self, im0) -> SolutionResults:
        """Monitor the frame, process object detections, and trigger alerts if thresholds are met.

        This method processes the input frame, extracts detections, annotates the frame with bounding boxes, and sends
        an email notification if the number of detected objects meets or exceeds the specified threshold and an alert
        has not already been sent.

        Args:
            im0 (np.ndarray): The input image or frame to be processed and annotated.

        Returns:
            (SolutionResults): Contains processed image `plot_im`, 'total_tracks' (total number of detected objects) and
                'email_sent' (whether an email alert was triggered).

        Examples:
            >>> alarm = SecurityAlarm()
            >>> frame = cv2.imread("path/to/image.jpg")
            >>> results = alarm.process(frame)
        """
        self.extract_tracks(im0)  # Extract tracks
        annotator = SolutionAnnotator(im0, line_width=self.line_width)  # Initialize annotator

        # Iterate over bounding boxes and classes index
        for box, cls, conf in zip(self.boxes, self.clss, self.confs):
            # Draw bounding box
            annotator.box_label(box, label=self.adjust_box_label(cls, conf), color=colors(cls, True))

        plot_im = annotator.result()
        total_det = len(self.clss)
        if total_det >= self.records and not self.email_sent and self.from_email:
            self.send_email(plot_im, total_det)

        self.display_output(plot_im)  # Display output with base class function

        # Return a SolutionResults
        return SolutionResults(plot_im=plot_im, total_tracks=len(self.boxes), email_sent=self.email_sent)
