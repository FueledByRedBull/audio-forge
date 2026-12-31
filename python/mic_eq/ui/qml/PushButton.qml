// A text button. `look` is "plain", "primary", "danger", "soft" (next recommended step), or "ghost" (quiet utility).
import QtQuick

KeyButton {
    id: btn
    property string look: "plain"
    readonly property bool hcDisabled: Look.hcDisabled(enabled)
    opacity: Look.controlOpacity(enabled)
    // Pressed sinks the face; where motion is reduced it takes a darker fill instead.
    readonly property bool tinted: pressed && Look.reducedMotion && !hcDisabled
    implicitHeight: 32
    implicitWidth: caption.implicitWidth + 28
    Accessible.role: Accessible.Button
    Accessible.name: text
    background: Rectangle {
        id: face
        radius: Look.t.radiusControl
        // Hover eases smoothly on `fill`, while press (`tinted`) responds immediately on pointer-down.
        property color fill: btn.look === "primary" ? (btn.hovered ? Look.t.accent_hover : Look.t.accent)
                           : btn.look === "danger" ? Look.t.action_destructive
                           : btn.look === "soft" ? (btn.hovered ? Look.t.control_hover : Look.t.accent_fill)
                           : btn.look === "ghost" ? (btn.hovered ? Look.t.control_surface : Qt.alpha(Look.t.control_surface, 0.58))
                           : btn.hovered ? Look.t.control_hover : Look.t.control_surface
        Behavior on fill { ColorAnimation { duration: Look.t.motionRow } }
        color: btn.hcDisabled ? Look.t.action_disabled_surface
             : btn.tinted ? (btn.look === "primary" ? Look.t.accent_pressed : Look.t.control_pressed)
             : fill
        border.color: btn.hcDisabled ? Look.t.action_disabled_border
                    : btn.look === "plain" ? Look.t.control_edge
                    : btn.look === "danger" ? Look.t.action_destructive_border
                    : btn.look === "soft" ? Look.t.accent_edge
                    : btn.look === "ghost" ? (Look.t.highContrast ? Look.t.control_edge : (btn.hovered ? Look.t.control_edge : Look.t.border_strong))
                    : "transparent"
        // Critically damped spring so a quick re-press continues from the current scale and velocity.
        scale: btn.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
        Behavior on scale {
            enabled: !Look.reducedMotion
            SpringAnimation {
                objectName: "pushButtonPressSpring"
                spring: Look.t.springPress.spring
                damping: Look.t.springPress.damping
                mass: Look.t.springPress.mass
                epsilon: Look.t.springPress.epsilon
            }
        }
        Rectangle {
            x: Math.max(4, parent.radius)
            y: 1
            width: Math.max(0, parent.width - 2 * x)
            height: 1
            color: Look.t.card_highlight
            visible: !btn.hcDisabled && !Look.t.highContrast && btn.look !== "primary" && btn.look !== "ghost"
        }
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: caption.color
            visible: btn.pressed && !btn.hcDisabled && Look.t.highContrast
        }
        FocusRing { control: btn }
    }
    contentItem: Text {
        id: caption
        text: btn.text
        textFormat: Text.PlainText
        color: btn.hcDisabled ? Look.t.action_disabled_text
             : btn.look === "primary" ? Look.t.text_on_accent
             : btn.look === "danger" ? (btn.tinted ? Look.t.hover_text : Look.t.text_on_emphasis)
             : btn.look === "soft" ? (btn.tinted && Look.t.highContrast ? Look.t.hover_text : Look.t.accent_bright)
             : btn.look === "ghost" ? (btn.hovered || btn.tinted ? Look.t.hover_text : Look.t.text_primary)
             : btn.hovered || btn.tinted ? Look.t.hover_text : Look.t.text_primary
        font.pixelSize: Look.fsBody
        font.weight: btn.look === "plain" || btn.look === "ghost" ? Font.Normal : Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
}
