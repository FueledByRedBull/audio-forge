// A status reading on a shared status proxy, in the colours of its state, with the reading's
// help on hover and focus. (Chip is the plain message in a dialog.)
import QtQuick

Rectangle {
    id: chip
    property var proxy
    // False when a button over the chip carries the text for assistive technology.
    property bool announced: true
    // One line, cut short with "..." when the chip is limited in width.
    property bool single: false
    readonly property string state_: Look.statusState(proxy)
    implicitHeight: chipText.implicitHeight + 12
    implicitWidth: chipText.implicitWidth + 24
    radius: Look.t.radiusControl
    color: Look.statusSurface(state_)
    border.color: Look.statusBorder(state_)
    Hint { text: chip.proxy ? Scene.hintFor(chipText, chip.proxy.toolTip) : "" }
    Text {
        id: chipText
        textFormat: Text.PlainText
        anchors.centerIn: parent
        width: Math.min(implicitWidth, chip.width - 24)
        text: chip.proxy ? chip.proxy.text : ""
        color: Look.statusText(chip.state_)
        font.pixelSize: Look.fsBody
        wrapMode: chip.single ? Text.NoWrap : Text.Wrap
        elide: Text.ElideRight
        Accessible.ignored: !chip.announced
        Accessible.name: chip.proxy && chip.proxy.name !== "" ? chip.proxy.name + ": " + text : text
        Accessible.description: chip.proxy ? chip.proxy.toolTip : ""
    }
}
