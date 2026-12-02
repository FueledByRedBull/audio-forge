// The Health line in the sidebar footer: a mark whose shape says the state, and the reading.
import QtQuick

Item {
    id: chip
    property var proxy
    readonly property string level: Look.statusState(proxy)
    readonly property string shown: proxy ? proxy.text : ""
    implicitHeight: 28
    implicitWidth: mark.width + 8 + healthText.implicitWidth
    Hint { text: chip.proxy ? Scene.hintFor(healthText, chip.proxy.toolTip) : "" }
    Text {
        id: healthText
        x: mark.width + 8
        width: Math.min(implicitWidth, chip.width - x)
        anchors.verticalCenter: parent.verticalCenter
        textFormat: Text.PlainText
        text: chip.shown
        color: chip.level === "warn" || chip.level === "bad" ? Look.t["status_" + chip.level + "_text"]
                                                             : Look.t.text_primary
        font.pixelSize: Look.fsCaption
        font.weight: Font.DemiBold
        elide: Text.ElideRight
        Accessible.ignored: true
    }
    StateMark {
        id: mark
        level: chip.level
        anchors.verticalCenter: parent.verticalCenter
    }
}
