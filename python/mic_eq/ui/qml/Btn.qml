// A PushButton that acts through a shared command, `look` as there.
import QtQuick

PushButton {
    id: btn
    property var proxy
    property string help: Look.proxyTip(proxy)
    text: Look.proxyText(proxy)
    enabled: Look.proxyEnabled(proxy, false)
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.name: Look.proxyName(proxy, text)
    Accessible.description: help
    Hint { text: btn.help }
}
