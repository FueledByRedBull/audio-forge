// A themed single-line text input used by prompts and the command palette.
import QtQuick
import QtQuick.Controls.Basic

TextField {
    id: inputField
    implicitHeight: 36
    leftPadding: 10
    rightPadding: 10
    color: Look.t.text_primary
    placeholderTextColor: Look.t.text_muted
    selectionColor: Look.t.accent
    selectedTextColor: Look.t.text_on_accent
    font.pixelSize: Look.fsBody
    background: Rectangle {
        radius: Look.t.radiusControl
        color: Look.t.control_surface
        border.color: Look.t.control_edge
        FocusRing {
            visible: inputField.activeFocus
        }
    }
}
