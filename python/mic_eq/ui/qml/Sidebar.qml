// Sidebar: the preset, the pages and the signal chain, and the health of the stream.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

Panel {
    id: sidebar
    objectName: "sidebar"
    // The shared model, whether the window is wide, and whether a stage is being inspected.
    required property var m
    required property bool wide
    required property bool inspecting
    // The Overview row's button, where focus goes when nothing else has a claim on it.
    readonly property Item overviewButton: overviewRow.button
    // A signal chain row asks to open: its stage's line of the chain, and the row's button.
    signal chainRowOpened(var row, Item button)
    // The sidebar row icons, as path data on an 18-unit grid, keyed as the rows' lines are.
    readonly property var rowIcons: ({
        overview: "M4 2.5h2.5a1.5 1.5 0 0 1 1.5 1.5v2.5a1.5 1.5 0 0 1 -1.5 1.5h-2.5a1.5 1.5 0 0 1 -1.5 -1.5v-2.5"
                  + "a1.5 1.5 0 0 1 1.5 -1.5zM11.5 2.5h2.5a1.5 1.5 0 0 1 1.5 1.5v2.5a1.5 1.5 0 0 1 -1.5 1.5h-2.5"
                  + "a1.5 1.5 0 0 1 -1.5 -1.5v-2.5a1.5 1.5 0 0 1 1.5 -1.5zM4 10h10a1.5 1.5 0 0 1 1.5 1.5v2.5"
                  + "a1.5 1.5 0 0 1 -1.5 1.5h-10a1.5 1.5 0 0 1 -1.5 -1.5v-2.5a1.5 1.5 0 0 1 1.5 -1.5z",
        cleanup: "M9 2a2.5 2.5 0 0 1 2.5 2.5v4a2.5 2.5 0 0 1 -2.5 2.5a2.5 2.5 0 0 1 -2.5 -2.5v-4"
                 + "a2.5 2.5 0 0 1 2.5 -2.5zM3.5 8.5a5.5 5.5 0 0 0 11 0M9 14v2.5",
        gate: "M2 12h3V6h3v8h3V4h3v8h2",
        suppression: "M2 9h2l1.5-5 2.5 10 2.5-8L12 11l1-2h3",
        deesser: "M2 12h4c1.6 0 2-6.5 3-6.5s1.4 6.5 3 6.5h4M9 3v12",
        eq: "M5 2.5v13M9 2.5v13M13 2.5v13M6.6 11a1.6 1.6 0 1 1 -3.2 0a1.6 1.6 0 1 1 3.2 0z"
            + "M10.6 6a1.6 1.6 0 1 1 -3.2 0a1.6 1.6 0 1 1 3.2 0zM14.6 10a1.6 1.6 0 1 1 -3.2 0a1.6 1.6 0 1 1 3.2 0z",
        compressor: "M3 3.5l5 5.5-5 5.5M15 3.5L10 9l5 5.5",
        warmth: "M2.5 14C5.5 14 7 12 9 9s3.5-5 6.5-5M3 9h12",
        limiter: "M2.5 4.5h13M3 15c1.5 0 2-4 3.5-4s1.5 3 3 3 2-9 3.5-9"
    })
    // Measure one row's text height so compact mode reacts to both short windows and large fonts.
    TextMetrics { id: navBodyMetrics; text: "Signal chain"; font.pixelSize: Look.fsBody; font.weight: Font.DemiBold }
    TextMetrics { id: navDetailMetrics; text: "Ready"; font.pixelSize: Look.fsCaption }
    readonly property int presetPadNormal: 10
    readonly property int presetPadCompact: 4
    readonly property real navTextHeight: Math.ceil(navBodyMetrics.height) + 1 + Math.ceil(navDetailMetrics.height)
    readonly property real normalRowHeight: Math.max(52, navTextHeight + 10)
    readonly property real normalPresetHeight: presetContent.implicitHeight + 2 * presetPadNormal
    readonly property real normalNavAvailable: height - (22 + 12 + 24 + 8) - normalPresetHeight - footer.implicitHeight
    readonly property real normalNavNeeded: (1 + sidebar.m.sidebar.chain.length) * normalRowHeight
        + 16 + Math.ceil(navBodyMetrics.height) + 6 + (sidebar.m.sidebar.chain.length + 1) * 2 + 24
    // Tighten vertical padding whenever the spacious chain would spill below the navigation fold.
    readonly property bool compact: height > 0 && normalNavNeeded > normalNavAvailable
    width: wide ? 256 : 220
    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: sidebar.compact ? 8 : 22
        anchors.leftMargin: 8
        anchors.rightMargin: 8
        anchors.bottomMargin: sidebar.compact ? 4 : 12
        spacing: sidebar.compact ? 3 : 12

        Item {
            id: presetBlock
            objectName: "presetBlock"
            readonly property var preset: sidebar.m.presets.status.data
            readonly property int pad: sidebar.compact ? sidebar.presetPadCompact : sidebar.presetPadNormal
            implicitHeight: presetContent.implicitHeight + 2 * pad
            Layout.fillWidth: true
            Layout.leftMargin: 4
            Layout.rightMargin: 4
            Accessible.name: sidebar.m.presets.status.name + ": " + sidebar.m.presets.status.text
            ColumnLayout {
                id: presetContent
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.leftMargin: presetBlock.pad
                anchors.rightMargin: presetBlock.pad
                anchors.topMargin: presetBlock.pad
                spacing: 8
                SectionLabel { text: "Preset" }
                RowLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    Text {
                        objectName: "presetName"
                        textFormat: Text.PlainText
                        text: presetBlock.preset.name
                        color: Look.t.text_primary
                        font.pixelSize: Look.fsLead
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                        Layout.maximumWidth: implicitWidth
                        // A name cut short is shown whole in the tooltip.
                        Hint { text: parent.truncated ? parent.text : "" }
                    }
                    // Saved and Unsaved share identical capsule geometry so transitions never jump.
                    Rectangle {
                        objectName: "presetSavedChip"
                        visible: !presetBlock.preset.modified
                        implicitWidth: savedRow.implicitWidth + 16
                        implicitHeight: 20
                        radius: 10
                        color: Look.t.status_ok_surface
                        border.color: Look.t.status_ok_border
                        Row {
                            id: savedRow
                            anchors.centerIn: parent
                            spacing: 4
                            LineIcon {
                                width: 11
                                height: 11
                                grid: 12
                                stroke: Look.t.status_ok_text
                                path: Look.checkPath
                                anchors.verticalCenter: parent.verticalCenter
                            }
                            Text {
                                textFormat: Text.PlainText
                                text: "Saved"
                                color: Look.t.status_ok_text
                                font.pixelSize: Look.fsCaption
                            }
                        }
                    }
                    Rectangle {
                        objectName: "presetUnsavedChip"
                        visible: presetBlock.preset.modified
                        implicitWidth: stateText.implicitWidth + 16
                        implicitHeight: 20
                        radius: 10
                        color: Look.t.status_warn_surface
                        border.color: Look.t.status_warn_border
                        Text {
                            id: stateText
                            textFormat: Text.PlainText
                            anchors.centerIn: parent
                            text: "Unsaved changes"
                            color: Look.t.status_warn_text
                            font.pixelSize: Look.fsCaption
                        }
                    }
                    Item { Layout.fillWidth: true }
                }
                Flow {
                    id: presetButtons
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.topMargin: 4
                    // With the undo and redo icons beside it, Presets takes the rest of the row.
                    Btn {
                        proxy: sidebar.m.presets.menu
                        width: Look.hasIcons ? Math.max(implicitWidth, presetButtons.width - undoIcon.width - redoIcon.width
                                                        - 2 * presetButtons.spacing)
                                             : implicitWidth
                    }
                    IconBtn { id: undoIcon; proxy: sidebar.m.presets.undo; glyph: sidebar.m.glyphs.undo; framed: true; visible: Look.hasIcons }
                    IconBtn { id: redoIcon; proxy: sidebar.m.presets.redo; glyph: sidebar.m.glyphs.redo; framed: true; visible: Look.hasIcons }
                    // Without a system icon font the two are spelled out.
                    Btn { proxy: sidebar.m.presets.undo; visible: !Look.hasIcons }
                    Btn { proxy: sidebar.m.presets.redo; visible: !Look.hasIcons }
                }
            }
            Rectangle {
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                height: 1
                color: Look.t.highContrast ? Look.t.panel_edge : "transparent"
                Gradient {
                    id: presetDividerGradient
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: "transparent" }
                    GradientStop { position: 0.12; color: Look.t.card_edge }
                    GradientStop { position: 0.88; color: Look.t.card_edge }
                    GradientStop { position: 1.0; color: "transparent" }
                }
                gradient: Look.t.highContrast ? null : presetDividerGradient
                Accessible.ignored: true
            }
        }

        Page {
            objectName: "sidebarNavPage"
            leftInset: 0
            // Room for the scroll bar only when there is one.
            rightInset: contentHeight > height ? 8 : 0
            spacing: sidebar.compact ? 1 : 2
            scrollName: "Navigation scroll bar"
            topEdgeColor: Look.t.sidebar_top
            bottomEdgeColor: Qt.tint(Look.t.sidebar_top, Qt.alpha(Look.t.sidebar_bottom, 0.55))
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.topMargin: sidebar.compact ? 0 : 8
            Accessible.role: Accessible.Grouping
            Accessible.name: "Navigation"
            NavRow {
                id: overviewRow
                objectName: "overviewNavRow"
                name: "Overview"
                wide: sidebar.wide
                compact: sidebar.compact
                detail: sidebar.m.overview.navLine
                icon: sidebar.rowIcons.overview
                current: sidebar.m.page.index === 0 && !sidebar.inspecting
                onOpened: {
                    sidebar.m.inspector.close()
                    sidebar.m.page.setIndex(0)
                }
                Layout.fillWidth: true
            }
            SectionLabel {
                text: "Signal chain"
                Layout.topMargin: sidebar.compact ? 4 : 16
                Layout.bottomMargin: sidebar.compact ? 1 : 6
                Layout.leftMargin: 12
            }
            Repeater {
                model: sidebar.m.sidebar.chain
                delegate: NavRow {
                    id: chainRow
                    required property var modelData
                    required property int index
                    readonly property var line: sidebar.m.sidebar.lines.lines[modelData.line]
                    objectName: "chainNavRow_" + modelData.line
                    name: modelData.name
                    wide: sidebar.wide
                    compact: sidebar.compact
                    toggle: modelData.toggle
                    statusBadge: !modelData.toggle && modelData.line === "cleanup" ? "Always on" : ""
                    detail: line.line + (modelData.line === "cleanup" && sidebar.m.v130 && sidebar.m.v130.aecEnabled ? " · AEC3" : "")
                    activity: line.activity
                    metered: line.metered
                    icon: sidebar.rowIcons[modelData.line] ?? ""
                    dim: !!modelData.toggle && !modelData.toggle.checked
                    chainPrev: index > 0
                    chainNext: index < sidebar.m.sidebar.chain.length - 1
                    chainActive: !dim
                    fullPage: modelData.page >= 0
                    current: modelData.page >= 0 ? sidebar.m.page.index === modelData.page
                                                 : sidebar.inspecting && sidebar.m.inspector.stageKey === modelData.key
                    onOpened: sidebar.chainRowOpened(modelData, chainRow.button)
                    Layout.fillWidth: true
                }
            }
        }

        ColumnLayout {
            id: footer
            objectName: "sidebarFooter"
            spacing: 8
            Layout.fillWidth: true
            Rectangle {
                implicitHeight: 1
                color: Look.t.highContrast ? Look.t.panel_edge : "transparent"
                Gradient {
                    id: footerDividerGradient
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: "transparent" }
                    GradientStop { position: 0.15; color: Look.t.card_edge }
                    GradientStop { position: 0.85; color: Look.t.card_edge }
                    GradientStop { position: 1.0; color: "transparent" }
                }
                gradient: Look.t.highContrast ? null : footerDividerGradient
                Layout.fillWidth: true
                Layout.bottomMargin: 4
            }
            HealthChip {
                id: healthChip
                objectName: "healthChip"
                proxy: sidebar.m.status.health
                current: healthToggle.on
                compact: sidebar.compact
                fullRowWidth: Math.max(0, sidebar.width - 16)
                Layout.maximumWidth: Math.max(0, sidebar.width - 16)
                ModelButton {
                    id: healthToggle
                    objectName: "healthToggle"
                    anchors.fill: parent
                    on: sidebar.m.page.index === sidebar.m.healthPage
                    onRequested: sidebar.m.page.setIndex(checked ? sidebar.m.healthPage : 0)
                    Accessible.role: Accessible.Button
                    // Named by what it shows; the action goes in the description.
                    Accessible.name: healthChip.shown
                    Accessible.description: checked ? "Hide audio health details" : "Show audio health details"
                    background: Item { FocusRing { control: healthToggle; outset: -2 } }
                }
            }
            StatusText {
                objectName: "statusCalibration"
                text: sidebar.m.status.calibration.text
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Layout.topMargin: 6
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                tip: truncated ? text : ""
            }
            // Tight enough that the link, compact-window toggle and gear share the narrow sidebar at a large font.
            RowLayout {
                spacing: 6
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 8
                LinkBtn {
                    proxy: sidebar.m.sidebar.measureLatency
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    Layout.maximumWidth: implicitWidth
                }
                Item { Layout.fillWidth: true }
                // Shell-level Compact window switcher beside Settings.
                IconBtn {
                    objectName: "compactWindowButton"
                    proxy: sidebar.m.presets ? sidebar.m.presets.compactWindow : null
                    visible: !!proxy && proxy.shown
                    iconPath: "M2.5 3.5h11a1 1 0 0 1 1 1v7a1 1 0 0 1 -1 1h-11a1 1 0 0 1 -1 -1v-7a1 1 0 0 1 1 -1zM8 8h4.5v3H8z"
                    label: "Compact"
                    framed: true
                }
                IconBtn {
                    objectName: "settingsButton"
                    glyph: sidebar.m.glyphs.settings
                    label: "Settings"
                    hint: "Settings"
                    framed: true
                    filled: current
                    current: sidebar.m.page.index === sidebar.m.settingsPage
                    onClicked: sidebar.m.page.setIndex(sidebar.m.settingsPage)
                    Accessible.selectable: true
                    Accessible.selected: current
                }
            }
        }
    }
}
