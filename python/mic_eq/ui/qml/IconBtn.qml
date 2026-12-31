// A glyph button (its `label` where the system has no icon font) on a shared command, or on
// the click it is given.
import QtQuick

KeyButton {
    id: iconBtn
    property var proxy: null
    property string glyph: ""
    // Optional vector path on a 16-unit grid rendered via LineIcon instead of a font glyph.
    property string iconPath: ""
    // Shown in place of the glyph when the system has no icon font.
    property string label: ""
    // Optional always-visible short label beside the glyph (e.g. "Undo").
    property string caption: ""
    property string hint: Look.proxyTip(proxy)
    // On a filled square, for a button that stands apart from the text around it.
    property bool filled: false
    // In a subtle toolbar control frame matching neighboring pickers.
    property bool framed: false
    // Worn while the page the button opens is the one shown, as a chosen tab wears it.
    property bool current: false
    readonly property bool hcDisabled: Look.hcDisabled(enabled)
    enabled: Look.proxyEnabled(proxy, true)
    opacity: Look.controlOpacity(enabled)
    implicitWidth: Math.max(filled || framed ? 32 : 30, contentRow.implicitWidth + (caption !== "" ? 18 : 16))
    implicitHeight: filled || framed ? 32 : 30
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.role: Accessible.Button
    Accessible.name: Look.proxyName(proxy, Look.proxyText(proxy) || hint)
    Accessible.description: proxy ? hint : ""
    Hint { text: iconBtn.hint }
    background: Rectangle {
        radius: iconBtn.framed && !iconBtn.filled ? Look.t.radiusToolbarControl : Look.t.radiusControl
        property color fill: iconBtn.hovered ? Look.t.control_hover
                           : iconBtn.filled || iconBtn.framed ? Look.t.control_surface : "transparent"
        Behavior on fill { ColorAnimation { duration: Look.t.motionRow } }
        color: iconBtn.hcDisabled ? Look.t.action_disabled_surface
             : iconBtn.pressed ? Look.t.control_pressed
             : iconBtn.current ? Look.t.control_hover : fill
        border.width: iconBtn.filled || iconBtn.framed || (iconBtn.current && !Look.t.highContrast) ? 1 : 0
        border.color: iconBtn.hcDisabled ? Look.t.action_disabled_border
                    : !iconBtn.enabled ? Look.t.control_edge
                    : iconBtn.current && !Look.t.highContrast ? Look.t.accent_edge
                    : iconBtn.framed && !iconBtn.filled && !Look.t.highContrast ? Look.t.panel_edge
                    : Look.t.border_strong
        scale: iconBtn.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
        Behavior on scale {
            enabled: !Look.reducedMotion
            SpringAnimation {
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
            visible: iconBtn.filled && !iconBtn.hcDisabled && !Look.t.highContrast
        }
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
    contentItem: Item {
        readonly property color color: face.color
        Row {
            id: contentRow
            anchors.centerIn: parent
            spacing: 5
            LineIcon {
                visible: iconBtn.iconPath !== ""
                width: 16
                height: 16
                grid: 16
                stroke: face.color
                path: iconBtn.iconPath
                anchors.verticalCenter: parent.verticalCenter
                Accessible.ignored: true
            }
            Text {
                id: face
                visible: iconBtn.iconPath === ""
                text: Look.hasIcons ? iconBtn.glyph : iconBtn.label
                textFormat: Text.PlainText
                font.family: Look.hasIcons ? Look.t.iconFont : Application.font.family
                font.pixelSize: Look.hasIcons ? (iconBtn.caption !== "" ? Look.fsBody : Look.fsLead) : Look.fsBody
                color: iconBtn.hcDisabled ? Look.t.action_disabled_text
                     : !iconBtn.enabled ? Look.t.text_primary
                     : iconBtn.current && !Look.t.highContrast ? Look.t.accent_bright
                     : iconBtn.pressed || iconBtn.hovered || iconBtn.current ? Look.t.hover_text : Look.t.text_muted
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                visible: iconBtn.caption !== "" && Look.hasIcons
                text: iconBtn.caption
                textFormat: Text.PlainText
                font.pixelSize: Look.fsBody
                font.weight: Font.Medium
                color: iconBtn.hcDisabled ? Look.t.action_disabled_text
                     : iconBtn.current && !Look.t.highContrast ? Look.t.accent_bright
                     : iconBtn.pressed || iconBtn.hovered || iconBtn.current ? Look.t.hover_text : Look.t.text_primary
                anchors.verticalCenter: parent.verticalCenter
                Accessible.ignored: true
            }
        }
    }
}
