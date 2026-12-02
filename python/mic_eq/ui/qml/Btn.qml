// A PushButton that acts through a shared command, `look` as there.
import QtQuick

PushButton {
    id: btn
    property var proxy
    property string help: proxy ? proxy.toolTip : ""
    text: proxy ? proxy.text : ""
    enabled: proxy ? proxy.enabled : false
    onClicked: if (proxy) Scene.press(this, proxy)
    Accessible.name: proxy && proxy.name !== "" ? proxy.name : text
    Accessible.description: help
    Hint { text: btn.help }
}
