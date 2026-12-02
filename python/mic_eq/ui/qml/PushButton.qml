// A text button. `look` is "plain", "primary", "danger" or "soft", the last for a step worth taking next.
import QtQuick

KeyButton {
    id: btn
    property string look: "plain"
    readonly property bool hcDisabled: !enabled && Look.t.highContrast
    opacity: enabled || Look.t.highContrast ? 1 : 0.45
    implicitHeight: 32
    implicitWidth: caption.implicitWidth + 28
    Accessible.role: Accessible.Button
    Accessible.name: text
    background: Rectangle {
        radius: Look.t.radiusControl
        color: btn.hcDisabled ? Look.t.action_disabled_surface
             : btn.look === "primary" ? (btn.hovered ? Look.t.accent_hover : Look.t.accent)
             : btn.look === "danger" ? Look.t.action_destructive
             : btn.look === "soft" ? (btn.hovered ? Look.t.control_hover : Look.t.accent_fill)
             : btn.hovered ? Look.t.control_hover : Look.t.control_surface
        border.color: btn.hcDisabled ? Look.t.action_disabled_border
                    : btn.look === "plain" ? Look.t.control_edge
                    : btn.look === "danger" ? Look.t.action_destructive_border
                    : btn.look === "soft" ? Look.t.accent_edge : "transparent"
        scale: btn.pressed ? 0.98 : 1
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
