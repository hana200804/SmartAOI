"""Localized form rows and Pydantic field errors for editable data pages."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QLineEdit, QWidget

from app.gui.i18n import register, tr

register(
    {
        "data.validation": ("Kiểm tra các trường sau", "Check these fields"),
        "data.validation.number": ("Cần nhập một số hợp lệ.", "Enter a valid number."),
        "data.validation.integer": ("Cần nhập một số nguyên.", "Enter a whole number."),
        "data.validation.min": ("Giá trị tối thiểu là {ge}.", "The minimum value is {ge}."),
        "data.validation.max": ("Giá trị tối đa là {le}.", "The maximum value is {le}."),
        "data.validation.above": ("Giá trị phải lớn hơn {gt}.", "The value must be above {gt}."),
        "data.validation.short": ("Giá trị quá ngắn.", "The value is too short."),
        "data.validation.missing": ("Trường bắt buộc.", "Required field."),
        "data.validation.time": ("Dùng định dạng HH:mm hoặc HH:mm:ss.", "Use HH:mm or HH:mm:ss."),
    }
)


class Fields(QWidget):
    """Build a labeled form from text, checkbox, and choice fields."""

    def __init__(
        self,
        prefix: str,
        definitions: dict[str, str | dict[str, str]],
        initial: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.definitions = definitions
        self.labels: dict[str, QLabel] = {}
        self.inputs: dict[str, QLineEdit | QCheckBox | QComboBox] = {}
        self.layout_form = QFormLayout(self)
        self.layout_form.setContentsMargins(0, 0, 0, 0)
        self.layout_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for key, definition in definitions.items():
            if isinstance(definition, dict):
                widget = QComboBox()
                for value in definition:
                    widget.addItem("", value)
            elif definition == "bool":
                widget = QCheckBox()
            else:
                widget = QLineEdit()
                widget.setReadOnly(definition == "readonly")
            label = QLabel()
            label.setBuddy(widget)
            self.labels[key], self.inputs[key] = label, widget
            self.layout_form.addRow(label, widget)
        if initial is not None:
            self.fill(initial)
        self.retranslate()

    def retranslate(self) -> None:
        for name, widget in self.inputs.items():
            self.labels[name].setText(tr(f"{self.prefix}.{name}"))
            if isinstance(widget, QComboBox):
                definition = self.definitions[name]
                assert isinstance(definition, dict)
                for index, text_key in enumerate(definition.values()):
                    widget.setItemText(index, tr(text_key))

    def fill(self, data: dict[str, Any]) -> None:
        for name, widget in self.inputs.items():
            value = data.get(name)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(widget.findData(value))
            else:
                widget.setText("" if value is None else str(value))

    def values(self) -> dict[str, Any]:
        result = {}
        for name, widget in self.inputs.items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentData()
            else:
                value = widget.text()
                if self.definitions[name] == "optional":
                    value = value.strip() or None
            result[name] = value
        return result


def validation_text(error: ValidationError, labels: dict[str, str], messages: dict[str, str]) -> str:
    kinds = {
        "float_parsing": "number",
        "float_type": "number",
        "int_parsing": "integer",
        "int_type": "integer",
        "greater_than_equal": "min",
        "less_than_equal": "max",
        "greater_than": "above",
        "string_too_short": "short",
        "missing": "missing",
        "time_parsing": "time",
    }
    result = []
    for item in error.errors(include_url=False):
        path = " / ".join(
            str(part + 1) if isinstance(part, int) else tr(labels.get(part, part)) for part in item["loc"]
        )
        context = item.get("ctx", {})
        key = messages.get(str(context.get("error")))
        if key:
            message = tr(key)
        elif kind := kinds.get(item["type"]):
            message = tr(f"data.validation.{kind}", **context)
        else:
            message = item["msg"]
        result.append(f"{path} · {message}" if path else message)
    return "\n".join((tr("data.validation"), *result))
