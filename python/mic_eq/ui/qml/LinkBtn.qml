// A quiet inline action link with a trailing chevron so it reads unmistakably as interactive.
import QtQuick
import QtQuick.Layouts

KeyButton {
    id: link
    property var proxy
    text: Look.proxyText(proxy)
    enabled: Look.proxyEnabled(proxy, false)
    readonly property bool hcDisabled: Look.hcDisabled(enabled)
    opacity: Look.controlOpacity(enabled)
    implicitWidth: linkRow.implicitWidth + 14
    implicitHeight: 26
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.role: Accessible.Button
    Accessible.name: text
    Accessible.description: Look.proxyTip(proxy)
    Hint { text: Look.proxyTip(link.proxy) }
    background: Rectangle {
        radius: Look.t.radiusControl
        color: link.hcDisabled ? "transparent"
             : link.pressed ? Look.t.control_pressed
             : link.hovered && !Look.t.highContrast ? Look.t.control_hover
             : Look.t.highContrast ? "transparent" : Qt.alpha(Look.t.control_surface, 0.72)
        border.width: link.hcDisabled || Look.t.highContrast ? 0 : 1
        border.color: link.hovered ? Look.t.control_edge : Look.t.panel_edge
        Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
        FocusRing { control: link; outset: 0 }
    }
    contentItem: Item {
        RowLayout {
            id: linkRow
            anchors.fill: parent
            anchors.leftMargin: 7
            anchors.rightMargin: 7
            spacing: 4
            Text {
                id: linkText
                text: link.text
                textFormat: Text.PlainText
                color: link.hcDisabled ? Look.t.action_disabled_text
                     : link.hovered ? Look.t.hover_text : Look.t.text_primary
                font.pixelSize: Look.fsCaption
                font.underline: link.hovered && Look.t.highContrast
                elide: Text.ElideRight
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.alignment: Qt.AlignVCenter
            }
            LineIcon {
                width: 10
                height: 10
                grid: 12
                path: "M4.5 2.5L8 6L4.5 9.5"
                stroke: link.hcDisabled ? Look.t.action_disabled_text
                      : link.hovered ? Look.t.hover_text : Look.t.text_muted
                Layout.alignment: Qt.AlignVCenter
                Accessible.ignored: true
            }
        }
    }
}
