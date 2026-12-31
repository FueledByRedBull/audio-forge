// One line (or promoted summary tile) of the Health page. The chip text is "Title: value".
// One tab stop that reads as a whole and shows the chip's help on focus, as it does on hover.
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Control {
    id: health
    property var row
    property bool tile: false
    readonly property var proxy: row.proxy
    readonly property string value: proxy.text.startsWith(row.title + ":")
                                    ? proxy.text.slice(row.title.length + 1).trim() : proxy.text
    readonly property string displayTitle: {
        if (row.title === "Latency")
            return health.tile ? "DSP latency" : "Estimated DSP latency"
        if (row.title === "Dropouts")
            return "Buffer dropouts"
        if (row.title === "Drops")
            return "Dropped frames"
        return row.title
    }
    readonly property string shownValue: value.charAt(0).toUpperCase() + value.slice(1)
    readonly property string state_: Look.statusState(proxy)
    activeFocusOnTab: true
    topPadding: tile ? 7 : 6
    bottomPadding: tile ? 7 : 6
    leftPadding: tile ? 11 : 0
    rightPadding: tile ? 11 : 0
    Accessible.role: Accessible.StaticText
    Accessible.name: proxy.name + ": " + shownValue
    Accessible.description: proxy.toolTip
    Hint { text: health.proxy.toolTip }
    background: Rectangle {
        visible: health.tile
        radius: Look.t.radiusControl
        color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.72)
        border.width: 1
        border.color: health.state_ === "bad" ? Look.t.status_bad_border
                    : health.state_ === "warn" ? Look.t.status_warn_border
                    : Look.t.panel_edge
    }
    FocusRing { control: health; outset: health.tile ? 1 : 3 }
    contentItem: Item {
        implicitWidth: health.tile ? tileLayout.implicitWidth : rowLayout.implicitWidth
        implicitHeight: health.tile ? tileLayout.implicitHeight : rowLayout.implicitHeight
        ColumnLayout {
            id: tileLayout
            visible: health.tile
            anchors.fill: parent
            spacing: 3
            Caption {
                text: health.displayTitle
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                elide: Text.ElideRight
                Layout.fillWidth: true
                Accessible.ignored: true
            }
            RowLayout {
                spacing: 6
                Layout.fillWidth: true
                Rectangle {
                    implicitWidth: 7
                    implicitHeight: 7
                    radius: 3.5
                    color: health.state_ === "ok" ? Look.t.status_ok_dot
                         : health.state_ === "warn" ? Look.t.status_warn_text
                         : health.state_ === "bad" ? Look.t.status_bad_text
                         : Look.t.border_strong
                    opacity: health.state_ === "idle" && !Look.t.highContrast ? 0.55 : 1.0
                    Accessible.ignored: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: health.shownValue
                    color: health.state_ === "warn" ? Look.t.status_warn_text
                         : health.state_ === "bad" ? Look.t.status_bad_text
                         : Look.t.text_primary
                    font.pixelSize: Look.fsLead + 1
                    font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                    Accessible.ignored: true
                }
            }
        }
        RowLayout {
            id: rowLayout
            visible: !health.tile
            anchors.fill: parent
            spacing: 10
            Rectangle {
                implicitWidth: 8
                implicitHeight: 8
                radius: 4
                color: health.state_ === "ok" ? Look.t.status_ok_dot
                     : health.state_ === "warn" ? Look.t.status_warn_text
                     : health.state_ === "bad" ? Look.t.status_bad_text
                     : Look.t.border_strong
                opacity: health.state_ === "idle" && !Look.t.highContrast ? 0.55 : 1.0
            }
            Caption {
                text: health.displayTitle
                color: Look.t.text_primary
                font.pixelSize: Look.fsBody + 1
                font.weight: Font.Medium
                Layout.preferredWidth: 168
                Accessible.ignored: true
            }
            Text {
                textFormat: Text.PlainText
                text: health.shownValue
                color: health.state_ === "warn" ? Look.t.status_warn_text
                     : health.state_ === "bad" ? Look.t.status_bad_text
                     : Look.t.text_primary
                font.pixelSize: Look.fsBody + 1
                font.weight: Font.Medium
                font.features: { "tnum": 1 }
                horizontalAlignment: Text.AlignRight
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Accessible.ignored: true
            }
        }
    }
}
