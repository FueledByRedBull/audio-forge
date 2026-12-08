// Mute: it stays pressed while the output is muted, in the mute violet; its words do not change.
// `proxy` is the shared mute command; `raised` gives it the top bar's raised fill and rounder corners.
import QtQuick

ModelButton {
    id: mute
    property var proxy
    property bool raised: false
    readonly property bool hcDisabled: !enabled && Look.t.highContrast
    on: proxy ? proxy.checked : false
    enabled: proxy ? proxy.enabled : false
    onRequested: proxy.click()
    opacity: enabled || Look.t.highContrast ? 1 : 0.45
    implicitWidth: muteMetrics.width + 28
    implicitHeight: 32
    Accessible.role: Accessible.Button
    Accessible.name: proxy ? proxy.name : ""
    Accessible.description: proxy ? proxy.toolTip : ""
    // A button that stays pressed toggles, so assistive technology can switch it as a toggle too.
    Accessible.onToggleAction: click()
    // Measured bold, so pressing it does not change its width.
    TextMetrics { id: muteMetrics; text: muteLabel.text; font.pixelSize: Look.fsBody; font.weight: Font.DemiBold }
    background: Rectangle {
        radius: mute.raised ? Look.t.radiusToolbarControl : Look.t.radiusControl
        // The fade belongs to `fill`; a press shows at once, over whatever it has reached.
        property color fill: mute.hcDisabled ? Look.t.action_disabled_surface
             : mute.on ? Look.t.mute_fill : mute.hovered ? Look.t.control_hover : Look.t.control_surface
        color: mute.pressed && !mute.hcDisabled ? Look.t.control_pressed : fill
        gradient: mute.raised && !mute.on && !mute.hovered && !mute.pressed && !mute.hcDisabled ? Look.raisedFill : null
        border.color: mute.hcDisabled ? Look.t.action_disabled_border
                    : mute.on ? Look.t.mute_edge : Look.t.control_edge
        Behavior on fill { ColorAnimation { duration: Look.t.motionRow } }
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: Look.t.hover_text
            visible: mute.pressed && !mute.hcDisabled && Look.t.highContrast
        }
        FocusRing { control: mute }
    }
    contentItem: Text {
        id: muteLabel
        text: "Mute"
        textFormat: Text.PlainText
        color: mute.hcDisabled ? Look.t.action_disabled_text
             : mute.pressed ? Look.t.hover_text
             : mute.on ? Look.t.mute_text : mute.hovered ? Look.t.hover_text : Look.t.text_primary
        font.pixelSize: Look.fsBody
        font.weight: mute.on ? Font.DemiBold : Font.Normal
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}
