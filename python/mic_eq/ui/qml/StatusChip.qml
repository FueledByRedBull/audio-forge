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
    // Tighter padding, caption size, left alignment, and truncate-only hint for the compact window.
    property bool compact: false
    readonly property string state_: Look.statusState(proxy)
    implicitHeight: chipText.implicitHeight + (compact ? 10 : 12)
    implicitWidth: chipText.implicitWidth + (compact ? 20 : 24)
    radius: Look.t.radiusControl
    color: Look.statusSurface(state_)
    border.color: Look.statusBorder(state_)
    Hint {
        text: chip.proxy
            ? (chip.compact ? chip.proxy.text : Scene.hintFor(chipText, chip.proxy.toolTip))
            : ""
        shown: !chip.compact || chipText.truncated
    }
    Text {
        id: chipText
        textFormat: Text.PlainText
        anchors.centerIn: chip.compact ? undefined : parent
        anchors.left: chip.compact ? parent.left : undefined
        anchors.right: chip.compact ? parent.right : undefined
        anchors.verticalCenter: chip.compact ? parent.verticalCenter : undefined
        anchors.leftMargin: chip.compact ? 10 : 0
        anchors.rightMargin: chip.compact ? 10 : 0
        width: chip.compact ? undefined : Math.min(implicitWidth, chip.width - 24)
        text: chip.proxy ? chip.proxy.text : ""
        color: Look.statusText(chip.state_)
        font.pixelSize: chip.compact ? Look.fsCaption : Look.fsBody
        wrapMode: chip.single || chip.compact ? Text.NoWrap : Text.Wrap
        elide: Text.ElideRight
        Accessible.ignored: !chip.announced
        Accessible.name: chip.proxy && chip.proxy.name !== "" ? chip.proxy.name + ": " + text : text
        Accessible.description: chip.proxy ? chip.proxy.toolTip : ""
    }
}
