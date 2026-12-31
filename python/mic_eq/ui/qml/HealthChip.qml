// The Health row in the sidebar footer: full-width navigation item matching NavRow styling.
import QtQuick

Item {
    id: chip
    property var proxy
    // Worn while the page the line opens is the one shown, as a chosen tab wears it.
    property bool current: false
    property bool compact: false
    property real fullRowWidth: 0
    readonly property string level: Look.statusState(proxy)
    readonly property string shown: proxy ? proxy.text : ""
    readonly property bool showChevron: !Look.t.highContrast
    readonly property real naturalWidth: 24 + mark.width + 8 + healthText.implicitWidth + (showChevron ? 16 : 0)
    implicitHeight: compact ? 28 : 30
    implicitWidth: Math.max(naturalWidth, fullRowWidth)
    Hint { text: chip.proxy ? Scene.hintFor(healthText, chip.proxy.toolTip) : "" }
    HoverHandler { id: chipHover }
    Rectangle {
        objectName: "healthCurrentGround"
        anchors.fill: parent
        radius: 12
        color: chip.current && Look.t.highContrast ? Look.t.accent_row_start
             : chip.current ? "transparent"
             : Look.t.control_hover
        border.width: !Look.t.highContrast && chip.current ? 1 : 0
        border.color: Look.t.accent_edge
        gradient: chip.current && !Look.t.highContrast ? healthActiveGrad : null
        visible: chip.current || chipHover.hovered
        Gradient {
            id: healthActiveGrad
            orientation: Gradient.Horizontal
            GradientStop { position: 0; color: Look.t.accent_row_start }
            GradientStop { position: 1; color: Look.t.accent_row_end }
        }
        Rectangle {
            visible: chip.current && !Look.t.highContrast
            x: 3
            width: 3
            height: 18
            radius: 1.5
            anchors.verticalCenter: parent.verticalCenter
            color: Look.t.accent
            Accessible.ignored: true
        }
        Rectangle {
            visible: chip.current && !Look.t.highContrast
            x: parent.radius
            y: 1
            width: Math.max(0, parent.width - 2 * parent.radius)
            height: 1
            color: Look.t.accent_edge
            Accessible.ignored: true
        }
    }
    Text {
        id: healthText
        x: 12 + mark.width + 8
        width: Math.max(0, chip.width - x - (chip.showChevron ? 24 : 12))
        anchors.verticalCenter: parent.verticalCenter
        textFormat: Text.PlainText
        text: chip.shown
        color: chip.current && Look.t.highContrast ? Look.t.hover_text
             : chip.level === "warn" || chip.level === "bad" ? Look.t["status_" + chip.level + "_text"]
             : Look.t.text_primary
        font.pixelSize: Look.fsBody
        font.weight: Font.DemiBold
        elide: Text.ElideRight
        Accessible.ignored: true
    }
    Text {
        objectName: "healthChevron"
        visible: chip.showChevron
        anchors.right: parent.right
        anchors.rightMargin: 12
        anchors.verticalCenter: parent.verticalCenter
        text: "\u203A"
        textFormat: Text.PlainText
        color: chipHover.hovered || chip.current ? Look.t.text_primary : Look.t.text_muted
        font.pixelSize: Look.fsLead
        Accessible.ignored: true
    }
    StatusMark {
        id: mark
        objectName: "healthMark"
        x: 12
        state_: chip.level
        badge: true
        anchors.verticalCenter: parent.verticalCenter
    }
}
