// A switch on a shared command (`proxy`), with the command's help on hover and focus.
import QtQuick

SwitchButton {
    id: toggle
    property var proxy
    on: Look.proxyChecked(proxy)
    enabled: Look.proxyEnabled(proxy, false)
    onRequested: if (proxy) proxy.click()
    Accessible.name: Look.proxyName(proxy, text)
    Accessible.description: Look.proxyTip(proxy)
    Hint { text: Look.proxyTip(toggle.proxy) }
}
