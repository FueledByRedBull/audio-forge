// A switch on a shared command (`proxy`), with the command's help on hover and focus.
import QtQuick

SwitchButton {
    id: toggle
    property var proxy
    on: proxy ? proxy.checked : false
    enabled: proxy ? proxy.enabled : false
    onRequested: proxy.click()
    Accessible.name: proxy && proxy.name !== "" ? proxy.name : text
    Accessible.description: proxy ? proxy.toolTip : ""
    Hint { text: toggle.proxy ? toggle.proxy.toolTip : "" }
}
