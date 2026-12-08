// A glyph button (its `label` where the system has no icon font) on a shared command, or on
// the click it is given.
import QtQuick

KeyButton {
    id: iconBtn
    property var proxy: null
    property string glyph: ""
    // Shown in place of the glyph when the system has no icon font.
    property string label: ""
    property string hint: proxy ? proxy.toolTip : ""
    // On a filled square, for a button that stands apart from the text around it.
    property bool filled: false
    // Worn while the page the button opens is the one shown, as a chosen tab wears it.
    property bool current: false
    readonly property bool hcDisabled: !enabled && Look.t.highContrast
    enabled: proxy ? proxy.enabled : true
    opacity: enabled || Look.t.highContrast ? 1 : 0.4
    implicitWidth: Math.max(filled ? 32 : 30, face.implicitWidth + 16)
    implicitHeight: filled ? 32 : 30
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.role: Accessible.Button
    Accessible.name: proxy && proxy.name !== "" ? proxy.name : proxy && proxy.text !== "" ? proxy.text : hint
    Accessible.description: proxy ? hint : ""
    Hint { text: iconBtn.hint }
    background: Rectangle {
        radius: iconBtn.filled ? Look.t.radiusControl + 4 : Look.t.radiusControl
        color: iconBtn.hcDisabled ? Look.t.action_disabled_surface
             : iconBtn.pressed ? Look.t.control_pressed
             : iconBtn.hovered || iconBtn.current ? Look.t.control_hover
             : iconBtn.filled ? Look.t.control_surface : "transparent"
        border.width: iconBtn.hcDisabled && iconBtn.filled ? 1 : 0
        border.color: Look.t.action_disabled_border
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: Look.t.hover_text
            visible: iconBtn.pressed && !iconBtn.hcDisabled && Look.t.highContrast
        }
        FocusRing { control: iconBtn }
    }
    contentItem: Text {
        id: face
        text: Look.hasIcons ? iconBtn.glyph : iconBtn.label
        textFormat: Text.PlainText
        font.family: Look.hasIcons ? Look.t.iconFont : Application.font.family
        font.pixelSize: Look.hasIcons ? Look.fsLead : Look.fsBody
        color: iconBtn.hcDisabled ? Look.t.action_disabled_text
             : iconBtn.pressed || iconBtn.hovered || iconBtn.current ? Look.t.hover_text : Look.t.text_muted
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }
}
