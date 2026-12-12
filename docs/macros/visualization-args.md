{% macro param_table(params=None) -%}
| Argument | Type | Default | Description |
| -------- | ---- | ------- | ----------- |
{% set default_params = {
    "show": ["bool", "False", "Open a window with annotated frames. In a notebook or headless environment, display `result.plot()` inline or save the output."],
    "save": ["bool", "False` in Python, CLI `True", "Write annotated images or videos to the run directory."],
    "save_frames": ["bool", "False", "Save each processed video frame as a JPEG, even when `save=False`."],
    "save_txt": ["bool", "False", "Write predictions to `labels/`. A detection row contains `class x_center y_center width height` with normalized coordinates. Other tasks use their own label formats."],
    "save_conf": ["bool", "False", "Append confidence scores to the labels written by `save_txt=True`."],
    "save_crop": ["bool", "False", "Save object crops under `crops/<class>/` for detection, instance segmentation, pose, and OBB. OBB crops follow the box rotation."],
    "show_labels": ["bool", "True", "Draw class labels next to the boxes."],
    "show_conf": ["bool", "True", "Show confidence scores on boxes. Predict can show scores alone with `show_labels=False`. In solutions such as Object Counting and Queue Management, hiding labels also hides scores."],
    "show_boxes": ["bool", "True", "Draw bounding boxes. Disable this to show instance masks or keypoints without boxes."],
    "line_width": ["int", "None", "Line thickness in pixels. Leave unset to scale it with image size."],
} %}
{% for param in params or default_params %}
{% if param in default_params %}
| `{{ param }}` | `{{ default_params[param][0] }}` | `{{ default_params[param][1] }}` | {{ default_params[param][2] }} |
{% endif %}
{% endfor %}
{%- endmacro -%}
