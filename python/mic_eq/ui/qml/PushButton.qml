// A text button. `look` is "plain", "primary", "danger" or "soft", the last for a step worth taking next.
import QtQuick

KeyButton {
    id: btn
    property string look: "plain"
    readonly property bool hcDisabled: !enabled && Look.t.highContrast
    opacity: enabled || Look.t.highContrast ? 1 : 0.45
    // Pressed sinks the face; where motion is reduced it takes a darker fill instead.
    readonly property bool tinted: pressed && Look.reducedMotion && !hcDisabled
    implicitHeight: 32
    implicitWidth: caption.implicitWidth + 28
    Accessible.role: Accessible.Button
    Accessible.name: text
    background: Rectangle {
        id: face
        radius: Look.t.radiusControl
        color: btn.hcDisabled ? Look.t.action_disabled_surface
             : btn.look === "primary" ? (btn.tinted ? Look.t.accent_pressed
                                         : btn.hovered ? Look.t.accent_hover : Look.t.accent)
             : btn.look === "danger" ? (btn.tinted ? Look.t.control_pressed : Look.t.action_destructive)
             : btn.look === "soft" ? (btn.tinted ? Look.t.control_pressed
                                      : btn.hovered ? Look.t.control_hover : Look.t.accent_fill)
             : btn.tinted ? Look.t.control_pressed : btn.hovered ? Look.t.control_hover : Look.t.control_surface
        border.color: btn.hcDisabled ? Look.t.action_disabled_border
                    : btn.look === "plain" ? Look.t.control_edge
                    : btn.look === "danger" ? Look.t.action_destructive_border
                    : btn.look === "soft" ? Look.t.accent_edge : "transparent"
        // A state and its transitions, so the press and the release each pick their own length
        // when they start.
        states: State {
            name: "pressed"
            when: btn.pressed && !Look.reducedMotion
            PropertyChanges { target: face; scale: Look.t.pressScale }
        }
        transitions: [
            Transition {
                to: "pressed"
                NumberAnimation { property: "scale"; duration: Look.movement(Look.t.motionPressIn); easing.type: Easing.OutCubic }
            },
            Transition {
                from: "pressed"
                NumberAnimation { property: "scale"; duration: Look.movement(Look.t.motionPressOut); easing.type: Easing.OutCubic }
            }
        ]
        FocusRing { control: btn }
    }
    contentItem: Text {
        id: caption
        text: btn.text
        textFormat: Text.PlainText
        color: btn.hcDisabled ? Look.t.action_disabled_text
             : btn.look === "primary" ? Look.t.text_on_accent
             : btn.look === "danger" ? Look.t.text_on_emphasis
             : btn.look === "soft" ? Look.t.accent_bright
             : btn.hovered ? Look.t.hover_text : Look.t.text_primary
        font.pixelSize: Look.fsBody
        font.weight: btn.look === "plain" ? Font.Normal : Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
}
