// One line of the Health page. The chip text is "Title: value". The line is one tab stop that
// reads as a whole and shows the chip's help on focus, as it does on hover.
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Control {
    id: health
    property var row
    readonly property var proxy: row.proxy
    readonly property string value: proxy.text.startsWith(row.title + ":")
                                    ? proxy.text.slice(row.title.length + 1).trim() : proxy.text
    readonly property string shownValue: value.charAt(0).toUpperCase() + value.slice(1)
    readonly property string state_: Look.statusState(proxy)
    activeFocusOnTab: true
    Accessible.role: Accessible.StaticText
    Accessible.name: proxy.name + ": " + shownValue
    Accessible.description: proxy.toolTip
    Hint { text: health.proxy.toolTip }
    FocusRing { control: health; outset: 3 }
    contentItem: RowLayout {
        spacing: 10
        Rectangle {
            implicitWidth: 8
            implicitHeight: 8
            radius: 4
            color: Look.statusText(health.state_)
        }
        Caption {
            text: health.row.title
            color: Look.t.text_primary
            Layout.preferredWidth: 110
            Accessible.ignored: true
        }
        Text {
            textFormat: Text.PlainText
            text: health.shownValue
            color: Look.t.text_primary
            font.pixelSize: Look.fsBody
            wrapMode: Text.Wrap
            Layout.fillWidth: true
            Accessible.ignored: true
        }
    }
}
