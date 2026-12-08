// A full-width row that opens the section under it.
import QtQuick
import QtQuick.Layouts

KeyButton {
    id: disclosure
    // Either the shared main-window model or an explicit expand glyph (for dialog scenes).
    property var m: null
    property string glyph: ""
    property bool open: false
    // When true, the caller owns `open` via a binding and responds to `toggleRequested()`.
    property bool managed: false
    property string subject: ""
    signal toggleRequested()
    implicitHeight: 38
    onClicked: {
        if (managed)
            toggleRequested()
        else
            open = !open
    }
    Accessible.role: Accessible.Button
    Accessible.name: (open ? "Hide " : "Show ") + (subject !== "" ? subject + " " : "") + text.toLowerCase()
    background: Rectangle {
        radius: Look.t.radiusControl
        // The fade belongs to `fill`, so a press shows without waiting for it.
        property color fill: disclosure.hovered || disclosure.open
               ? Look.t.control_surface : Look.t.control_surface_alt
        color: disclosure.pressed ? Look.t.control_pressed : fill
        border.color: Look.t.control_edge
        Behavior on fill { ColorAnimation { duration: Look.t.motionColor } }
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: Look.t.hover_text
            visible: disclosure.pressed && Look.t.highContrast
        }
        FocusRing { control: disclosure }
    }
    contentItem: RowLayout {
        spacing: 8
        readonly property bool hcPressed: disclosure.pressed && Look.t.highContrast
        Text {
            textFormat: Text.PlainText
            text: disclosure.text
            color: parent.hcPressed ? Look.t.hover_text : Look.t.text_primary
            font.pixelSize: Look.fsBody
            font.weight: Font.Medium
            leftPadding: 12
            Layout.fillWidth: true
        }
        Text {
            textFormat: Text.PlainText
            text: disclosure.open ? "Hide" : "Show"
            color: parent.hcPressed ? Look.t.hover_text : Look.t.text_muted
            font.pixelSize: Look.fsCaption
        }
        Chevron {
            m: disclosure.m
            glyph: disclosure.glyph
            color: parent.hcPressed ? Look.t.hover_text : Look.t.text_primary
            Layout.rightMargin: 14
            rotation: disclosure.open ? 180 : 0
            Behavior on rotation { NumberAnimation { duration: Look.movement(Look.t.motionColor) } }
        }
    }
}
