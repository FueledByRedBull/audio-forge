// A short message set off in the colours and mark of its state: `tone` is ok, warn, bad, info or idle.
// A `tip` is shown on hover and read as the chip's description.
import QtQuick
import QtQuick.Layouts

Rectangle {
    id: chip
    property string text
    property string tone: "idle"
    property string tip
    implicitHeight: Math.max(chipMark.implicitHeight, words.implicitHeight) + 12
    radius: Look.t.radiusControl
    color: Look.t["status_" + tone + "_surface"]
    border.color: Look.t["status_" + tone + "_border"]
    Rectangle {
        visible: !Look.t.highContrast
        x: Math.max(4, parent.radius)
        y: 1
        width: Math.max(0, parent.width - 2 * x)
        height: 1
        color: Look.t.card_highlight
    }
    Accessible.role: Accessible.StaticText
    Accessible.name: text
    Accessible.description: tip
    HoverHandler { id: hover; enabled: chip.tip !== "" }
    Tip {
        text: chip.tip
        shown: chip.tip !== "" && hover.hovered
    }
    RowLayout {
        anchors.fill: parent
        anchors.margins: 6
        anchors.leftMargin: 10
        anchors.rightMargin: 10
        spacing: 8
        StatusMark {
            id: chipMark
            objectName: "chipMark"
            state_: chip.tone
            color: Look.t["status_" + chip.tone + "_text"]
            Layout.alignment: Qt.AlignTop
            Layout.topMargin: Math.max(0, Math.round((Look.fsCaption * 1.3 - height) / 2))
        }
        Text {
            id: words
            text: chip.text
            textFormat: Text.PlainText
            color: Look.t["status_" + chip.tone + "_text"]
            font.pixelSize: Look.fsCaption
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            verticalAlignment: Text.AlignVCenter
            Layout.fillWidth: true
            Accessible.ignored: true
        }
    }
}
