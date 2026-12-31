// Main window scene: the layout shell and the focus router. Controls consume shared state from
// quick_shell.py; values, control metadata and commands live in the Python presentation models.
// The toolbar, the sidebar, the pages and the inspector are files of their own.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

Rectangle {
    id: root

    required property QuickBridge ui
    readonly property var m: ui.model
    readonly property bool wide: width >= 1200
    readonly property bool running: m.top.stop.enabled
    readonly property bool pressing: pointer.active
    // The text sizes of the app font, as the scene's tests read them.
    readonly property int fsCaption: Look.fsCaption
    readonly property int fsBody: Look.fsBody
    readonly property int fsLead: Look.fsLead
    readonly property int fsHeading: Look.fsHeading
    readonly property int fsTitle: Look.fsTitle
    readonly property int fsDisplay: Look.fsDisplay
    // The sidebar and the main pane stand apart on the window ground by this gap.
    readonly property int panelGap: 10
    // The inspector sits at the right under the toolbar. A wide window gives it a rail of its own
    // and the main pane narrows; a narrower one lays it over the pane as glass.
    readonly property bool inspecting: m.inspector.shown
    readonly property bool docked: wide
    readonly property int inspectorGap: 12
    // The room is made or given back at once, so the pane lays out once per open or close; only
    // the inspector slides, by a transform.
    readonly property real inspectorRoom: docked && inspecting ? inspector.travel : 0
    // The sidebar row that opened the inspector, where focus returns to.
    property Item inspectorOrigin: null

    color: Look.t.window_ground

    // The controls hold back their help while a pointer button is down.
    Binding { target: Scene; property: "pressing"; value: root.pressing }
    onPressingChanged: if (pressing) tip.close()
    // Another page or the Overview row closes the inspector too; focus never stays on the hidden panel.
    onInspectingChanged: {
        if (inspecting)
            return
        for (let item = Window.activeFocusItem; item; item = item.parent) {
            if (item === inspector) {
                returnFocus(Qt.OtherFocusReason)
                return
            }
        }
    }
    // Esc closes a tip that keyboard focus opened, as it closes one the help button opened;
    // without a tip it closes the inspector.
    Keys.onEscapePressed: event => {
        if (tip.visible)
            tip.close()
        else if (inspecting)
            closeInspector(Qt.TabFocusReason)
        else
            event.accepted = false
    }

    // One shared tooltip, so long help text wraps and matches the theme; the controls reach
    // it through Scene.
    Tip {
        id: tip
        objectName: "tooltip"
        delay: 500
        Component.onCompleted: Scene.tip = tip
        Component.onDestruction: if (Scene.tip === tip) Scene.tip = null
    }

    // The menu a button opens (the presets, the microphones, a settings row's choices).
    ActionMenuPopup {
        id: actionMenu
        objectName: "actionMenu"
        Component.onCompleted: Scene.menu = actionMenu
        Component.onDestruction: if (Scene.menu === actionMenu) Scene.menu = null
    }

    // The window's keyboard shortcuts, each through the action its menu entry or button uses.
    Instantiator {
        model: root.m.keys
        delegate: Shortcut {
            required property var modelData
            sequence: modelData.shortcut
            enabled: modelData.enabled && root.ui.focused
            autoRepeat: modelData.autoRepeat
            context: Qt.WindowShortcut
            onActivated: modelData.click()
        }
    }

    // A chain row opens its own page, or else its stage's inspector beside the Overview; the row of
    // the open inspector closes it.
    function openChainRow(row, button) {
        const reason = button.visualFocus ? Qt.TabFocusReason : Qt.MouseFocusReason
        if (row.page >= 0) {
            m.page.setIndex(row.page)
        } else if (inspecting && m.inspector.stageKey === row.key) {
            closeInspector(reason)
        } else {
            m.page.setIndex(0)
            inspectorOrigin = button
            m.inspector.show(row.key)
            const panel = inspector.panelFor(row.key)
            if (panel)
                panel.first.forceActiveFocus(reason)
        }
    }

    // Focus goes back to the row that opened the inspector, or else to the Overview row. It moves
    // before the close, so the close finds it outside the panel.
    function closeInspector(reason) {
        returnFocus(reason)
        m.inspector.close()
    }

    function returnFocus(reason) {
        (inspectorOrigin ?? sidebar.overviewButton).forceActiveFocus(reason)
    }

    Toolbar {
        id: toolbar
        m: root.m
        running: root.running
        sidebarEnd: sidebar.x + sidebar.width
    }

    Sidebar {
        id: sidebar
        anchors.left: parent.left
        anchors.top: toolbar.bottom
        anchors.bottom: parent.bottom
        anchors.margins: root.panelGap
        m: root.m
        wide: root.wide
        inspecting: root.inspecting
        onChainRowOpened: (row, button) => root.openChainRow(row, button)
    }

    // Declared before the main panel, so the pane covers it while it fades out on close.
    Rectangle {
        objectName: "inspectorRail"
        anchors.right: parent.right
        anchors.top: toolbar.bottom
        anchors.bottom: parent.bottom
        // Fills the rail room at once on open (avoiding bare window ground while the panel slides
        // onto it); on close it slides out opaque behind the widened pane; under reduced motion
        // it fades in and out with the panel.
        width: inspector.travel
        visible: root.docked && inspector.visible
        opacity: Look.reducedMotion ? inspector.opacity : 1
        transform: Translate {
            x: root.inspecting || Look.reducedMotion ? 0 : (1 - inspector.progress) * inspector.travel
        }
        color: Look.t.rail_surface
        // Quiet drawer edge matching panel hairlines without a glaring bright seam.
        Rectangle {
            x: 0
            width: 1
            height: parent.height
            color: Look.t.panel_edge
        }
        Rectangle {
            x: 1
            width: 1
            height: parent.height
            visible: !Look.t.highContrast
            color: Qt.alpha(Look.t.panel_highlight, 0.22)
        }
    }

    // The main pane's raised panel, with a cool sheen across its top. It gives way to the rail
    // of a docked inspector.
    Panel {
        id: mainPanel
        objectName: "mainPanel"
        anchors.left: sidebar.right
        anchors.right: parent.right
        anchors.top: toolbar.bottom
        anchors.bottom: parent.bottom
        anchors.margins: root.panelGap
        anchors.rightMargin: root.panelGap + root.inspectorRoom
        topColor: Look.t.pane_top
        bottomColor: Look.t.pane_bottom
        Canvas {
            id: sheen
            readonly property color glow: Look.t.pane_glow
            readonly property color warmGlow: Qt.alpha(Look.t.accent, 0.045)
            readonly property bool highContrast: Look.t.highContrast
            anchors.fill: parent
            Accessible.ignored: true
            // A resize repaints a Canvas by itself; a theme change does not.
            onGlowChanged: requestPaint()
            onWarmGlowChanged: requestPaint()
            onHighContrastChanged: requestPaint()
            onPaint: {
                const ctx = getContext("2d")
                ctx.reset()
                const r = Look.t.radiusPanel
                ctx.beginPath()
                ctx.roundedRect(0, 0, width, height, r, r)
                ctx.clip()
                // An ellipse 700 by 260 across, centred above the top edge.
                ctx.save()
                const squash = 260 / 700
                ctx.translate(width * 0.3, -60)
                ctx.scale(1, squash)
                const sheenFill = ctx.createRadialGradient(0, 0, 0, 0, 0, 700)
                sheenFill.addColorStop(0, glow)
                sheenFill.addColorStop(0.7, "transparent")
                ctx.fillStyle = sheenFill
                ctx.fillRect(-width * 0.3, 0, width, (height + 60) / squash)
                ctx.restore()
                // Subtle warm-amber studio horizon kiss from the top-right.
                if (!highContrast) {
                    ctx.save()
                    const warmSquash = 220 / 520
                    ctx.translate(width * 0.85, -90)
                    ctx.scale(1, warmSquash)
                    const warmFill = ctx.createRadialGradient(0, 0, 0, 0, 0, 520)
                    warmFill.addColorStop(0, warmGlow)
                    warmFill.addColorStop(0.75, "transparent")
                    ctx.fillStyle = warmFill
                    ctx.fillRect(-width * 0.85, 0, width, (height + 90) / warmSquash)
                    ctx.restore()
                }
            }
        }
    }

    ColumnLayout {
        id: mainPane
        objectName: "mainPane"
        anchors.left: mainPanel.left
        anchors.right: mainPanel.right
        anchors.top: mainPanel.top
        anchors.bottom: mainPanel.bottom
        anchors.leftMargin: root.wide ? 24 : 12
        anchors.rightMargin: root.wide ? 16 : 4
        anchors.topMargin: root.wide ? 26 : 16
        anchors.bottomMargin: 8
        spacing: 12

        // Under the toolbar, so Start and Mute stay where they are when one appears.
        Repeater {
            model: root.m.banners
            delegate: Rectangle {
                id: banner
                required property var modelData
                visible: modelData.shown
                Layout.fillWidth: true
                Layout.leftMargin: 8
                Layout.rightMargin: 16
                implicitHeight: bannerText.implicitHeight + 16
                radius: Look.t.radiusControl
                color: Look.t.status_warn_surface
                border.color: Look.t.status_warn_border
                Text {
                    id: bannerText
                    textFormat: Text.PlainText
                    anchors.fill: parent
                    anchors.margins: 8
                    text: banner.modelData.text
                    color: Look.t.status_warn_text
                    font.pixelSize: Look.fsBody
                    wrapMode: Text.Wrap
                    Accessible.role: Accessible.AlertMessage
                    Accessible.name: banner.modelData.name + ": " + text
                }
            }
        }

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.m.page.index

            OverviewPage {
                m: root.m
                ui: root.ui
                running: root.running
                wide: root.wide
                topEdgeColor: Look.t.pane_top
                bottomEdgeColor: Look.t.pane_bottom
            }
            HealthPage {
                m: root.m
                ui: root.ui
                topEdgeColor: Look.t.pane_top
                bottomEdgeColor: Look.t.pane_bottom
            }
            SettingsPage {
                m: root.m
                topEdgeColor: Look.t.pane_top
                bottomEdgeColor: Look.t.pane_bottom
            }
            EqualizerPage {
                m: root.m
                ui: root.ui
                running: root.running
            }
        }

        // The latest message, in one line at the foot of the main pane.
        StatusText {
            objectName: "statusMessage"
            text: root.m.status.message.text
            Layout.fillWidth: true
            Layout.leftMargin: 8
            Layout.rightMargin: 16
            tip: truncated ? text : ""
        }
    }

    Inspector {
        id: inspector
        m: root.m
        ui: root.ui
        open: root.inspecting
        docked: root.docked
        gap: root.inspectorGap
        topEdge: toolbar.y + toolbar.height
        pane: mainPane
        onCloseRequested: reason => root.closeInspector(reason)
    }

    // Ctrl+K opens it (its window action is in command_palette.py); it lies over every pane.
    CommandPalette {
        objectName: "commandPalette"
        commands: root.m.palette
        backdrop: mainPane
        fallbackFocus: sidebar.overviewButton
    }

    // On top, so a press is seen before the control under it takes focus:
    // a clicked control is already under the pointer and must not be scrolled away.
    Item {
        anchors.fill: parent
        z: 1
        PointHandler { id: pointer }
    }
}
