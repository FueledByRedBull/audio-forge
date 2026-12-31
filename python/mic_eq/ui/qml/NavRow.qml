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
    // Quiet right-aligned badge for always-on stages that have no bypass toggle (e.g. Input cleanup).
    property string statusBadge: ""
    // How hard the stage works, 0 to 1, drawn as a bar after the state line when metered.
    property real activity: 0
    property bool metered: false
    // The row's icon as path data.
    property string icon: ""
    // Signal-chain vertical flow spine flags.
    property bool chainPrev: false
    property bool chainNext: false
    property bool chainActive: false
    // Signals a full-workspace page (e.g. Equalizer) versus a right-hand stage inspector drawer.
    property bool fullPage: false
    readonly property bool tiled: icon !== "" && wide
    readonly property int tileSize: compact ? 26 : 32
    readonly property real textLeft: tiled ? 12 + tileSize + 10 : 12
    readonly property bool showStatusBadge: !toggle && statusBadge !== "" && wide && !compact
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
                Rectangle {
                    objectName: "navActiveBar"
                    visible: !Look.t.highContrast
                    x: 3
                    width: 3
                    height: nav.compact ? 16 : 22
                    radius: 1.5
                    anchors.verticalCenter: parent.verticalCenter
                    color: Look.t.accent
                    Accessible.ignored: true
                }
                Rectangle {
                    objectName: "navActiveHighlight"
                    visible: !Look.t.highContrast
                    x: parent.radius
                    y: 1
                    width: Math.max(0, parent.width - 2 * parent.radius)
                    height: 1
                    color: Look.t.accent_edge
                    Accessible.ignored: true
                }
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
            // Vertical audio-flow spine connecting adjacent signal-chain icon tiles.
            Item {
                visible: nav.tiled && !Look.t.highContrast && (nav.chainPrev || nav.chainNext)
                anchors.fill: parent
                Accessible.ignored: true
                readonly property color spineColor: nav.current ? Qt.alpha(Look.t.accent, 0.42)
                    : Qt.alpha(Look.t.border_strong, 0.60)
                Rectangle {
                    visible: nav.chainPrev
                    x: 12 + nav.tileSize / 2 - 0.75
                    y: 0
                    width: 1.5
                    height: Math.max(0, (parent.height - nav.tileSize) / 2)
                    color: parent.spineColor
                    Accessible.ignored: true
                }
                Rectangle {
                    visible: nav.chainNext
                    x: 12 + nav.tileSize / 2 - 0.75
                    y: (parent.height + nav.tileSize) / 2
                    width: 1.5
                    height: Math.max(0, parent.height - y)
                    color: parent.spineColor
                    Accessible.ignored: true
                }
            }
            Rectangle {
                visible: nav.tiled
                x: 12
                width: nav.tileSize
                height: nav.tileSize
                radius: nav.compact ? 8 : 10
                anchors.verticalCenter: parent.verticalCenter
                // Off, the tile keeps only its edge.
                border.color: navButton.current ? Look.t.accent_tile_edge : Look.t.tile_edge
                scale: navButton.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
                Behavior on scale {
                    enabled: !Look.reducedMotion
                    SpringAnimation {
                        spring: Look.t.springPress.spring
                        damping: Look.t.springPress.damping
                        mass: Look.t.springPress.mass
                        epsilon: Look.t.springPress.epsilon
                    }
                }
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
                Row {
                    width: parent.width
                    spacing: 4
                    Text {
                        id: navTitle
                        width: Math.min(implicitWidth, Math.max(0, parent.width
                            - (nav.showStatusBadge ? statusBadgePill.implicitWidth + 6 : 0)
                            - (fullPageCue.visible ? fullPageCue.width + 4 : 0)))
                        text: nav.name
                        textFormat: Text.PlainText
                        color: (nav.current || navButton.pressed) && Look.t.highContrast ? Look.t.hover_text
                             : nav.dim ? Look.t.text_dim : Look.t.text_primary
                        font.pixelSize: nav.compact ? Look.fsBody : Look.fsBody + 1
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
                    }
                    LineIcon {
                        id: fullPageCue
                        objectName: "navFullPageCue"
                        visible: nav.fullPage && nav.wide && !nav.compact && !Look.t.highContrast
                        width: 11
                        height: 11
                        grid: 12
                        stroke: nav.current ? Look.t.accent_soft
                              : navButton.hovered ? Look.t.text_muted : Look.t.text_dim
                        path: "M3.5 8.5L8.5 3.5M5 3.5h3.5V7"
                        anchors.verticalCenter: navTitle.verticalCenter
                        Accessible.ignored: true
                    }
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
                        font.pixelSize: nav.compact ? Look.fsCaption : Look.fsBody
                        elide: Text.ElideRight
                    }
                    // Empty while the stage is idle; a stage that is off shows none.
                    Rectangle {
                        id: activityBar
                        visible: nav.metered && !nav.dim
                        width: nav.wide ? 52 : 36
                        height: 5
                        radius: 2.5
                        anchors.verticalCenter: navDetail.verticalCenter
                        color: Look.t.activity_track
                        Accessible.ignored: true
                        // Gain reduction reads right-to-left in warm amber, matching studio dynamics meters.
                        Rectangle {
                            anchors.right: parent.right
                            width: parent.width * nav.activity
                            height: parent.height
                            radius: parent.radius
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0; color: Look.t.activity_high }
                                GradientStop { position: 1; color: Look.t.activity_low }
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
    Rectangle {
        id: statusBadgePill
        objectName: "navAlwaysOnBadge"
        visible: nav.showStatusBadge
        anchors.right: parent.right
        anchors.rightMargin: 10
        y: Math.max(6, Math.round(textColumn.y + (navTitle.height - height) / 2))
        implicitWidth: statusBadgeText.implicitWidth + 10
        implicitHeight: 19
        radius: 9.5
        color: nav.current && !Look.t.highContrast ? Look.t.accent_fill : Look.t.control_surface
        border.width: 1
        border.color: nav.current && !Look.t.highContrast ? Look.t.accent_edge : Look.t.panel_edge
        Accessible.ignored: true
        Text {
            id: statusBadgeText
            anchors.centerIn: parent
            textFormat: Text.PlainText
            text: nav.statusBadge
            color: nav.current && !Look.t.highContrast ? Look.t.accent_soft : Look.t.text_muted
            font.pixelSize: Look.fsCaption
            Accessible.ignored: true
        }
    }
}
