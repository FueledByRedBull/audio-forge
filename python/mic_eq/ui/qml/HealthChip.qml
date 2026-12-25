// The Health line in the sidebar footer: a mark whose shape says the state, and the reading.
import QtQuick

Item {
    id: chip
    property var proxy
    // Worn while the page the line opens is the one shown, as a chosen tab wears it.
    property bool current: false
    readonly property string level: Look.statusState(proxy)
    readonly property string shown: proxy ? proxy.text : ""
    implicitHeight: 28
    implicitWidth: mark.width + 8 + healthText.implicitWidth
    Hint { text: chip.proxy ? Scene.hintFor(healthText, chip.proxy.toolTip) : "" }
    Rectangle {
        objectName: "healthCurrentGround"
        anchors.fill: parent
        anchors.leftMargin: -8
        anchors.rightMargin: -8
        radius: Look.t.radiusControl
        color: Look.t.control_hover
        visible: chip.current
    }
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
    StatusMark {
        id: mark
        objectName: "healthMark"
        state_: chip.level
        badge: true
        anchors.verticalCenter: parent.verticalCenter
    }
}
