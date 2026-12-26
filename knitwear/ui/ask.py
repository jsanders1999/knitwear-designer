"""Messages, questions and pickers. Use these instead of Qt's ready-made functions.

Qt draws the window frame itself on GNOME with Wayland, and takes the frame's shadow off windows
that have a fixed size. Message boxes and the like then end up 20 pixels too small and cut off
their buttons, so their size limit is lifted here.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QDialog, QInputDialog, QMessageBox

NO_LIMIT = 16777215     # QWIDGETSIZE_MAX


class _Roomy:
    def event(self, e):
        gone = e.type() == QEvent.DeferredDelete        # then super() deletes this window
        done = super().event(e)
        if gone:
            return done
        # Qt sets the limit again whenever it lays out the window.
        if self.maximumWidth() < NO_LIMIT or self.maximumHeight() < NO_LIMIT:
            self.setMaximumSize(NO_LIMIT, NO_LIMIT)
        return done


class MessageBox(_Roomy, QMessageBox):
    pass


class InputDialog(_Roomy, QInputDialog):
    pass


def _run(d: QDialog) -> int:
    done = d.exec()
    d.deleteLater()
    return done


def inform(parent, title: str, text: str):
    _run(MessageBox(QMessageBox.Information, title, text, QMessageBox.Ok, parent))


def warn(parent, title: str, text: str):
    _run(MessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, parent))


def save_first(parent) -> bool | None:
    """True to save, False to go on without saving, None when cancelled."""
    b = MessageBox(QMessageBox.Question, "Unsaved changes", "Save the changes to this design first?",
                   QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, parent)
    b.setDefaultButton(QMessageBox.Save)
    return {QMessageBox.Save: True, QMessageBox.Discard: False}.get(_run(b))


def confirm(parent, title: str, text: str) -> bool:
    b = MessageBox(QMessageBox.Question, title, text, QMessageBox.Yes | QMessageBox.No, parent)
    return _run(b) == QMessageBox.Yes


def choose(parent, title: str, label: str, items: list[str], current: int = 0) -> int | None:
    """Index of the chosen item; None when cancelled."""
    d = InputDialog(parent)
    d.setWindowTitle(title)
    d.setLabelText(label)
    d.setComboBoxItems(items)
    d.setTextValue(items[current])
    return items.index(d.textValue()) if _run(d) == QDialog.Accepted else None


def text(parent, title: str, label: str, value: str = "") -> str | None:
    """The text that was typed; None when cancelled or empty."""
    d = InputDialog(parent)
    d.setWindowTitle(title)
    d.setLabelText(label)
    d.setTextValue(value)
    return (d.textValue().strip() or None) if _run(d) == QDialog.Accepted else None


def colour(parent, title: str, value: str = "#ffffff") -> str | None:
    """The chosen colour as #rrggbb; None when cancelled."""
    d = QColorDialog(QColor(value), parent)     # not a subclass, so that it is the desktop's own picker
    d.setWindowTitle(title)
    return d.selectedColor().name() if _run(d) == QDialog.Accepted else None
