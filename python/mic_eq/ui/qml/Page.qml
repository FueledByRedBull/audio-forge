// A scrolling page of cards and controls in a column: `content` is the column.
import QtQuick
import QtQuick.Layouts

ScrollArea {
    id: page
    default property alias content: column.data
    property alias spacing: column.spacing
    // The room left of the content, and right of it where the scroll bar runs.
    property int leftInset: 8
    property int rightInset: 16
    scrollName: "Page scroll bar"
    // The page's ground behind its content; it stays put while the content scrolls.
    property color ground: "transparent"
    maskEdges: Qt.colorEqual(ground, "transparent")
    // The height the page keeps from its content: the room above the column and below it.
    readonly property int verticalOverhead: 24
    contentHeight: column.implicitHeight + verticalOverhead
    // A mouse drag belongs to the controls; wheel, scroll bar and touch still scroll.
    acceptedButtons: Qt.NoButton
    followed: column
    following: !Scene.pressing
    Rectangle {
        parent: page
        anchors.fill: parent
        z: -1
        radius: Look.t.radiusCard
        color: page.ground
    }
    ColumnLayout {
        id: column
        x: page.leftInset
        y: 4
        width: parent.width - page.leftInset - page.rightInset
        spacing: 16
    }
}
