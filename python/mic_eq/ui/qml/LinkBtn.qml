// A command shown as underlined text beside the note it belongs to.
import QtQuick

KeyButton {
    id: link
    property var proxy
    text: Look.proxyText(proxy)
    enabled: Look.proxyEnabled(proxy, false)
    readonly property bool hcDisabled: Look.hcDisabled(enabled)
    opacity: Look.controlOpacity(enabled)
    implicitWidth: linkText.implicitWidth
    implicitHeight: 24
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.role: Accessible.Button
    Accessible.name: text
    Accessible.description: Look.proxyTip(proxy)
    Hint { text: Look.proxyTip(link.proxy) }
    background: Item { FocusRing { control: link; outset: 0 } }
    contentItem: Text {
        id: linkText
        text: link.text
        textFormat: Text.PlainText
        leftPadding: 4
        rightPadding: 4
        color: link.hcDisabled ? Look.t.action_disabled_text
             : link.hovered ? Look.t.hover_text : Look.t.accent_text
        font.pixelSize: Look.fsCaption
        font.underline: true
        verticalAlignment: Text.AlignVCenter
    }
}
