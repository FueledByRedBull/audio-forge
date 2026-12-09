// The cross that closes a dialog or a panel, drawn as two strokes so it needs no icon font.
// Esc does the same, so that is its description.
pragma ComponentBehavior: Bound
import QtQuick

KeyButton {
    id: closer
    implicitWidth: 30
    implicitHeight: 30
    Accessible.role: Accessible.Button
    Accessible.name: "Close"
    Accessible.description: "Esc"
    background: Rectangle {
        radius: Look.t.radiusControl
        color: closer.pressed ? Look.t.control_pressed : closer.hovered ? Look.t.control_hover : "transparent"
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: Look.t.hover_text
            visible: closer.pressed && Look.t.highContrast
        }
        FocusRing { control: closer }
    }
    contentItem: Item {
        Repeater {
            model: [45, -45]
            delegate: Rectangle {
                required property int modelData
                anchors.centerIn: parent
                width: 14
                height: 2
                radius: 1
                rotation: modelData
                color: closer.pressed || closer.hovered ? Look.t.hover_text : Look.t.text_muted
            }
        }
    }
}
