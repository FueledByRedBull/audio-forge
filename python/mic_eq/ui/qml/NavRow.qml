// One sidebar row: an icon tile, a button with the name and a state line, and the stage's
// switch if it has one.
import QtQuick

Item {
    id: nav
    property string name
    property string detail: ""
    property bool current: false
    property bool dim: false
    // A narrow window leaves the icon tiles out, so names stay whole.
    property bool wide: false
    // A short window trims the row padding so the full chain stays visible.
    property bool compact: false
    property var toggle: null
    // How hard the stage works, 0 to 1, drawn as a bar after the state line when metered.
    property real activity: 0
    property bool metered: false
    // The row's icon as path data.
    property string icon: ""
    readonly property bool tiled: icon !== "" && wide
    readonly property int tileSize: compact ? 26 : 32
    readonly property real textLeft: tiled ? 12 + tileSize + 10 : 12
    readonly property real textRight: !!toggle ? 54 : 12
    // The row's button, where focus goes back to when what it opened closes.
    readonly property alias button: navButton
    signal opened()
    implicitHeight: Math.max(compact ? 38 : 52, textColumn.implicitHeight + (compact ? 2 : 10))
    KeyButton {
        id: navButton
        readonly property bool current: nav.current
        anchors.fill: parent
        onClicked: nav.opened()
        Accessible.role: Accessible.Button
        Accessible.name: nav.name
        Accessible.description: nav.detail
        Accessible.selectable: true
        Accessible.selected: nav.current
        // Hover fills the row, and a press fills it at once, the selected row too; keyboard focus
        // only draws the ring.
        background: Rectangle {
            radius: nav.compact ? 11 : 14
            // The fade belongs to `fill`, so a press shows without waiting for it.
            property color fill: navButton.hovered && !navButton.current ? Look.t.control_hover : "transparent"
            color: navButton.pressed ? Look.t.control_pressed : fill
            Behavior on fill { ColorAnimation { duration: Look.t.motionRow } }
            // The selected row lights from its left end.
            Rectangle {
                anchors.fill: parent
                radius: parent.radius
                opacity: navButton.current ? 1 : 0
                border.color: Look.t.accent_edge
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0; color: Look.t.accent_row_start }
                    GradientStop { position: 1; color: Look.t.accent_row_end }
                }
                Behavior on opacity { NumberAnimation { duration: Look.t.motionRow } }
            }
            // The selected fill is the focus colour under a contrast theme: ring it in the text on it.
            Rectangle {
                objectName: "hcPressOutline"
                anchors.fill: parent
                anchors.margins: 2
                radius: Math.max(0, parent.radius - 2)
                color: "transparent"
                border.width: 2
                border.color: Look.t.hover_text
                visible: navButton.pressed && Look.t.highContrast
            }
            FocusRing {
                control: navButton
                outset: -2
                border.color: navButton.current && Look.t.highContrast ? Look.t.hover_text : Look.t.focus_ring
            }
        }
        contentItem: Item {
            Rectangle {
                visible: nav.tiled
                x: 12
                width: nav.tileSize
                height: nav.tileSize
                radius: nav.compact ? 8 : 10
                anchors.verticalCenter: parent.verticalCenter
                // Off, the tile keeps only its edge.
                border.color: navButton.current ? Look.t.accent_tile_edge : Look.t.tile_edge
                gradient: Gradient {
                    GradientStop {
                        position: 0
                        color: navButton.current ? Look.t.accent_tile_top : nav.dim ? "transparent" : Look.t.tile_top
                    }
                    GradientStop {
                        position: 1
                        color: navButton.current ? Look.t.accent_tile_bottom
                                                 : nav.dim ? "transparent" : Look.t.tile_bottom
                    }
                }
                LineIcon {
                    anchors.centerIn: parent
                    path: nav.icon
                    stroke: navButton.current ? Look.t.accent_bright : nav.dim ? Look.t.text_dim : Look.t.tile_icon
                }
            }
            Column {
                id: textColumn
                x: nav.textLeft
                width: parent.width - nav.textLeft - nav.textRight
                anchors.verticalCenter: parent.verticalCenter
                spacing: nav.compact ? 0 : 1
                Text {
                    width: parent.width
                    text: nav.name
                    textFormat: Text.PlainText
                    color: (nav.current || navButton.pressed) && Look.t.highContrast ? Look.t.hover_text
                         : nav.dim ? Look.t.text_dim : Look.t.text_primary
                    font.pixelSize: Look.fsBody
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                    Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
                }
                Row {
                    visible: nav.detail !== ""
                    width: parent.width
                    spacing: 8
                    Text {
                        id: navDetail
                        width: Math.min(implicitWidth, parent.width - (activityBar.visible ? activityBar.width + 8 : 0))
                        text: nav.detail
                        textFormat: Text.PlainText
                        color: (nav.current || navButton.pressed) && Look.t.highContrast ? Look.t.hover_text
                             : nav.current ? Look.t.accent_soft : nav.dim ? Look.t.text_dim : Look.t.text_muted
                        font.pixelSize: Look.fsCaption
                        elide: Text.ElideRight
                    }
                    // Empty while the stage is idle; a stage that is off shows none.
                    Rectangle {
                        id: activityBar
                        visible: nav.metered && !nav.dim
                        width: 36
                        height: 4
                        radius: 2
                        anchors.verticalCenter: navDetail.verticalCenter
                        color: Look.t.activity_track
                        Accessible.ignored: true
                        Rectangle {
                            width: parent.width * nav.activity
                            height: parent.height
                            radius: parent.radius
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0; color: Look.t.activity_low }
                                GradientStop { position: 1; color: Look.t.activity_high }
                            }
                        }
                    }
                }
            }
        }
    }
    ChainSwitch {
        visible: !!nav.toggle
        proxy: nav.toggle
        anchors.right: parent.right
        anchors.rightMargin: 12
        anchors.verticalCenter: parent.verticalCenter
    }
}
