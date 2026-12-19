// Equalizer page: the graph with its layers, the selected band's controls, and what the
// calibration found.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Effects
import QtQuick.Layouts
import AudioForge

Page {
    id: equalizerPage
    objectName: "equalizerPage"
    // The shared model, the bridge (for stepping the band), and whether the audio runs.
    required property var m
    required property QuickBridge ui
    required property bool running
    readonly property var eq: m.eq
    readonly property int bandIndex: eq.band.index
    readonly property var band: eq.bands[bandIndex]
    readonly property color bandColor: Look.t.bandColors[bandIndex]
    readonly property bool calibrated: eq.diagnostics.data.calibrated
    // Which layers the graph draws: "total", "tone" or "auto_eq", as the Show buttons pick.
    property string show: "total"
    readonly property var view: eq.views.find(choice => choice.key === show)
    ground: Look.t.pane_surface
    onBandIndexChanged: connector.follow()

    // The More menu's help entry opens the graph's help under the menu's button.
    Connections {
        target: equalizerPage.eq.helpSource
        function onHelpRequested() { Scene.showTip(moreButton, equalizerPage.eq.help, true) }
    }

    // The page header: the title over what each layer holds, then what the graph shows
    // and the actions. A narrow page puts those on a line of their own.
    GridLayout {
        id: eqHeader
        objectName: "equalizerHeader"
        readonly property real availableWidth: equalizerPage.width - equalizerPage.leftInset - equalizerPage.rightInset
        readonly property real controlsWidth: showControls.implicitWidth + eqControls.columnSpacing + actionControls.implicitWidth
        readonly property bool roomy: availableWidth >= controlsWidth + 300
        columns: roomy ? 2 : 1
        columnSpacing: 12
        rowSpacing: 12
        Layout.fillWidth: true
        Layout.maximumWidth: availableWidth
        Layout.topMargin: 4
        ColumnLayout {
            spacing: 2
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            // The layer line elides before the controls beside it give way.
            Layout.preferredWidth: equalizerTitleRow.implicitWidth
            RowLayout {
                id: equalizerTitleRow
                spacing: 8
                Heading {
                    objectName: "equalizerTitle"
                    text: "Equalizer"
                }
                // An EQ that is off keeps its controls at full strength; this says why nothing happens.
                Caption { text: "Off"; visible: !equalizerPage.eq.toggle.checked }
            }
            Caption {
                objectName: "equalizerLayers"
                text: equalizerPage.eq.layers.text
                tip: truncated ? text : ""
                Layout.fillWidth: true
            }
        }
        GridLayout {
            id: eqControls
            readonly property bool oneRow: eqHeader.roomy || eqHeader.availableWidth >= eqHeader.controlsWidth
            columns: oneRow ? 2 : 1
            columnSpacing: 8
            rowSpacing: 8
            Layout.fillWidth: !eqHeader.roomy
            Layout.alignment: eqHeader.roomy ? (Qt.AlignTop | Qt.AlignRight) : Qt.AlignTop
            RowLayout {
                id: showControls
                spacing: 8
                Caption { text: "Show" }
                // Which layers the graph draws; one is always chosen.
                Rectangle {
                    id: showGroup
                    objectName: "eqShow"
                    implicitWidth: showRow.implicitWidth + 6
                    implicitHeight: 32
                    Layout.rightMargin: 4
                    radius: Look.t.radiusControl + 2
                    color: Look.t.control_surface
                    border.color: Look.t.control_edge
                    Accessible.role: Accessible.Grouping
                    Accessible.name: "Show on the graph"
                    // Left and right move the choice, as in a radio group; the group is one Tab stop.
                    function step(by) {
                        const views = equalizerPage.eq.views
                        let index = views.findIndex(choice => choice.key === equalizerPage.show)
                        index = (index + by + views.length) % views.length
                        // Focus first: the choice that keeps focus keeps its Tab stop.
                        showChoices.itemAt(index).forceActiveFocus(Qt.TabFocusReason)
                        equalizerPage.show = views[index].key
                    }
                    Row {
                        id: showRow
                        x: 3
                        y: 3
                        Repeater {
                            id: showChoices
                            model: equalizerPage.eq.views
                            delegate: KeyButton {
                                id: choice
                                required property var modelData
                                // The chosen layer, worn as a current page tab wears it.
                                readonly property bool current: equalizerPage.show === modelData.key
                                objectName: "eqShow_" + modelData.key
                                text: modelData.text
                                implicitWidth: choiceText.implicitWidth + 24
                                implicitHeight: 26
                                focusPolicy: current ? Qt.StrongFocus : Qt.ClickFocus
                                onClicked: equalizerPage.show = modelData.key
                                Keys.onLeftPressed: showGroup.step(-1)
                                Keys.onRightPressed: showGroup.step(1)
                                Accessible.role: Accessible.RadioButton
                                Accessible.name: text
                                Accessible.description: modelData.tip
                                Accessible.checkable: true
                                Accessible.checked: current
                                Hint { text: choice.modelData.tip }
                                background: Rectangle {
                                    radius: Look.t.radiusControl
                                    color: choice.current ? Look.t.control_hover : "transparent"
                                    FocusRing { control: choice }
                                }
                                contentItem: Text {
                                    id: choiceText
                                    text: choice.text
                                    textFormat: Text.PlainText
                                    color: choice.current ? Look.t.hover_text
                                         : choice.hovered ? Look.t.text_primary : Look.t.text_muted
                                    font.pixelSize: Look.fsBody
                                    font.weight: Font.DemiBold
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                        }
                    }
                }
            }
            RowLayout {
                id: actionControls
                spacing: 8
                Btn { objectName: "runAutoEqButton"; proxy: equalizerPage.m.presets.autoEq; look: "soft" }
                // The tone presets, the layer resets and the graph's help.
                Btn {
                    id: moreButton
                    objectName: "eqMore"
                    proxy: equalizerPage.eq.menu
                    text: "More"
                    implicitWidth: moreFace.implicitWidth + 28
                    // The help it opened goes when focus moves on, or on Escape.
                    onActiveFocusChanged: if (!activeFocus) Scene.hideTip(this)
                    Keys.onEscapePressed: Scene.hideTip(this)
                    contentItem: Item {
                        implicitWidth: moreFace.implicitWidth
                        implicitHeight: moreFace.implicitHeight
                        Row {
                            id: moreFace
                            anchors.centerIn: parent
                            spacing: 6
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: moreButton.text
                                textFormat: Text.PlainText
                                color: moreButton.hovered ? Look.t.hover_text : Look.t.text_primary
                                font.pixelSize: Look.fsBody
                            }
                            Chevron {
                                m: equalizerPage.m
                                anchors.verticalCenter: parent.verticalCenter
                                color: moreButton.hovered ? Look.t.hover_text : Look.t.text_muted
                                font.pixelSize: Look.fsTick
                            }
                        }
                    }
                }
            }
        }
    }

    // Under the header: hold to compare on the left, the edit history on the right.
    RowLayout {
        id: historyRow
        spacing: 12
        Layout.fillWidth: true
        HoldBtn {
            objectName: "holdOriginal"
            proxy: equalizerPage.eq.compare
            Layout.alignment: Qt.AlignTop
            // Short of room the label shortens before anything overlaps; the tip and name keep it whole.
            Layout.fillWidth: true
            Layout.minimumWidth: shortWidth
            Layout.preferredWidth: implicitWidth
            Layout.maximumWidth: implicitWidth
        }
        Item { Layout.fillWidth: true; Layout.minimumWidth: 0 }
        // Undo, then how many edits are unsaved and the latest one in words, with its age.
        ColumnLayout {
            id: undoHistory
            objectName: "undoHistory"
            readonly property var history: equalizerPage.m.presets.history
            spacing: 2
            Layout.alignment: Qt.AlignTop
            // A fixed column at the right edge; the chip and the caption elide inside it.
            Layout.minimumWidth: 30 + 6 + 48
            Layout.preferredWidth: 240
            Layout.maximumWidth: 240
            // The caption's line stays reserved, so the graph below never moves when it appears.
            Layout.minimumHeight: undoRow.implicitHeight + spacing + undoCaption.implicitHeight
            RowLayout {
                id: undoRow
                spacing: 6
                Layout.alignment: Qt.AlignRight
                Layout.fillWidth: false
                Layout.maximumWidth: undoHistory.width
                IconBtn {
                    objectName: "equalizerUndo"
                    proxy: equalizerPage.m.presets.undo
                    glyph: equalizerPage.m.glyphs.undo
                    label: "Undo"
                }
                StatusChip {
                    objectName: "undoChip"
                    proxy: undoHistory.history
                    visible: undoHistory.history.count > 0
                    single: true
                    Layout.fillWidth: true
                    Layout.maximumWidth: implicitWidth
                }
            }
            Caption {
                id: undoCaption
                objectName: "undoCaption"
                text: undoHistory.history.caption
                visible: text !== ""
                font.pixelSize: Look.fsCaption
                horizontalAlignment: Text.AlignRight
                tip: truncated ? text : ""
                Layout.fillWidth: true
            }
        }
    }

    // The graph in its well, taking the height the page leaves it; the connector runs
    // from the band's handle down to its panel.
    Rectangle {
        id: graphWell
        objectName: "eqGraphWell"
        readonly property int inset: 6
        // B held on the focused graph plays the original; the graph ends only its own hold.
        property bool holdingOriginal: false
        readonly property bool originalHeld: equalizerPage.eq.compare.held
        onOriginalHeldChanged: if (!originalHeld) holdingOriginal = false
        function endOriginal() {
            if (holdingOriginal) {
                holdingOriginal = false
                equalizerPage.eq.compare.release()
            }
        }
        readonly property real room: equalizerPage.height - equalizerPage.verticalOverhead
                                     - eqHeader.Layout.topMargin - eqHeader.implicitHeight
                                     - historyRow.implicitHeight - bandPanel.implicitHeight
                                     - eqFooter.implicitHeight - 4 * equalizerPage.spacing
        implicitHeight: Math.max(eqGraph.implicitHeight + 2 * inset, Math.floor(room))
        radius: Look.t.radiusWell
        color: Look.t.data_surface
        border.color: Look.t.border
        Layout.fillWidth: true
        EQGraphItem {
            id: eqGraph
            objectName: "eqGraph"
            graph: equalizerPage.eq.curve
            show: equalizerPage.show
            x: graphWell.inset
            y: graphWell.inset
            width: graphWell.width - 2 * graphWell.inset
            height: graphWell.height - 2 * graphWell.inset
            implicitHeight: 320
            activeFocusOnTab: true
            Accessible.role: Accessible.Graphic
            Accessible.name: "Equalizer graph"
            Accessible.description: "Showing " + equalizerPage.view.text + ". "
                                    + (eqGraph.graph ? eqGraph.graph.accessibleDescription : "")
            onHandlesChanged: connector.follow()
            onGrabbedChanged: if (eqGraph.grabbed) connector.snapToHandle()
            onActiveFocusChanged: if (!eqGraph.activeFocus) graphWell.endOriginal()
            onVisibleChanged: if (!eqGraph.visible) graphWell.endOriginal()
            Keys.onPressed: event => {
                if (event.key !== Qt.Key_B || event.modifiers !== Qt.NoModifier)
                    return
                event.accepted = true
                if (!event.isAutoRepeat && !graphWell.holdingOriginal && equalizerPage.eq.compare.enabled) {
                    equalizerPage.eq.compare.press()
                    graphWell.holdingOriginal = equalizerPage.eq.compare.held
                }
            }
            Keys.onReleased: event => {
                if (event.key !== Qt.Key_B)
                    return
                event.accepted = true
                if (!event.isAutoRepeat)
                    graphWell.endOriginal()
            }
            FocusRing { visible: parent.activeFocus }
        }
        // While the original plays, in words: the colour is never the only sign. It sits
        // on the region strip, above the plot, so no handle is ever under it.
        Rectangle {
            objectName: "originalPill"
            visible: equalizerPage.eq.compare.held
            x: Math.round((graphWell.width - width) / 2)
            y: graphWell.inset + Math.max(0, Math.round((equalizerPage.eq.regionStrip - height) / 2))
            width: Math.min(pillText.implicitWidth + 24, graphWell.width - 24)
            height: pillText.implicitHeight + 8
            radius: height / 2
            color: Look.t.status_info_surface
            border.color: Look.t.status_info_border
            Accessible.role: Accessible.AlertMessage
            Accessible.name: pillText.text
            Text {
                id: pillText
                x: 12
                y: 4
                width: parent.width - 24
                text: equalizerPage.eq.compare.pill
                textFormat: Text.PlainText
                color: Look.t.status_info_text
                font.pixelSize: Look.fsCaption
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
                horizontalAlignment: Text.AlignHCenter
                Accessible.ignored: true
            }
        }
        Rectangle {
            id: connector
            property real handleX: 0
            property real handleBottom: 0
            // Set while the line moves to another band's handle; a handle that is dragged, or a
            // graph that is resized, is followed 1:1 instead.
            property bool gliding: false
            property int lastBand: -1
            objectName: "bandConnector"
            // The Auto-EQ view draws no band handles to run from.
            visible: equalizerPage.view.bands
            function snapToHandle() {
                gliding = false
                const band = equalizerPage.bandIndex
                lastBand = band
                handleX = eqGraph.handleX(band)
                handleBottom = eqGraph.handleBottom(band)
                x = Qt.binding(() => eqGraph ? eqGraph.x + Math.round(connector.handleX) : 0)
                y = Qt.binding(() => eqGraph ? eqGraph.y + connector.handleBottom : 0)
            }
            function follow() {
                const band = equalizerPage.bandIndex
                const shouldGlide = band !== lastBand && lastBand >= 0 && visible && !eqGraph.grabbed && !Look.reducedMotion
                gliding = shouldGlide
                lastBand = band
                handleX = eqGraph.handleX(band)
                handleBottom = eqGraph.handleBottom(band)
                if (!shouldGlide) {
                    x = Qt.binding(() => eqGraph ? eqGraph.x + Math.round(connector.handleX) : 0)
                    y = Qt.binding(() => eqGraph ? eqGraph.y + connector.handleBottom : 0)
                }
            }
            x: eqGraph ? eqGraph.x + Math.round(handleX) : 0
            y: eqGraph ? eqGraph.y + handleBottom : 0
            Behavior on x {
                enabled: !Look.reducedMotion && connector.gliding
                SpringAnimation {
                    id: xGlide
                    spring: Look.t.springControl.spring
                    damping: Look.t.springControl.damping
                    mass: Look.t.springControl.mass
                    epsilon: Look.t.springControl.epsilon
                    onRunningChanged: if (!xGlide.running && !yGlide.running) connector.gliding = false
                }
            }
            // It hangs from the new handle as it goes, so its height eases with it.
            Behavior on y {
                enabled: !Look.reducedMotion && connector.gliding
                SpringAnimation {
                    id: yGlide
                    spring: Look.t.springControl.spring
                    damping: Look.t.springControl.damping
                    mass: Look.t.springControl.mass
                    epsilon: Look.t.springControl.epsilon
                    onRunningChanged: if (!xGlide.running && !yGlide.running) connector.gliding = false
                }
            }
            width: 1
            height: Math.max(0, bandPanel.y - graphWell.y - y)
            color: equalizerPage.bandColor
            Accessible.ignored: true
            Component.onCompleted: follow()
        }
    }

    // The selected band on a grounded card docked under the graph in the page's flow;
    // it sits on the page rather than floating over it, so it uses an honest opaque card.
    Item {
        id: bandPanel
        objectName: "bandPanel"
        readonly property bool shadows: GraphicsInfo.api !== GraphicsInfo.Software
        implicitHeight: panelColumn.implicitHeight + 2 * 14
        Layout.fillWidth: true
        Layout.maximumWidth: 760
        Layout.alignment: Qt.AlignHCenter
        Accessible.role: Accessible.Grouping
        Accessible.name: "EQ band " + (equalizerPage.bandIndex + 1)
        Rectangle {
            anchors.fill: parent
            radius: Look.t.radiusCard
            border.color: Look.t.card_edge
            gradient: Gradient {
                GradientStop { position: 0; color: Look.t.card_top }
                GradientStop { position: 1; color: Look.t.card_surface }
            }
            Rectangle {
                x: parent.radius
                y: 1
                width: parent.width - 2 * parent.radius
                height: 1
                color: Look.t.card_highlight
            }
            layer.enabled: bandPanel.shadows
            layer.effect: MultiEffect {
                shadowEnabled: true
                shadowColor: "black"
                shadowOpacity: 0.4
                shadowBlur: 0.8
                shadowVerticalOffset: 5
            }
        }
        ColumnLayout {
            id: panelColumn
            x: 24
            y: 14
            width: parent.width - 48
            spacing: 12
            RowLayout {
                spacing: 8
                Layout.fillWidth: true
                // The band's number on its colour, beside the graph's handle in the same colour.
                Rectangle {
                    implicitWidth: 22
                    implicitHeight: 22
                    radius: 11
                    color: equalizerPage.bandColor
                    Layout.rightMargin: 2
                    Accessible.ignored: true
                    Text {
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        text: equalizerPage.bandIndex + 1
                        color: Look.t.text_on_data_color
                        font.pixelSize: Look.fsCaption
                        font.weight: Font.Bold
                    }
                }
                Text {
                    objectName: "bandTitle"
                    textFormat: Text.PlainText
                    text: "Band " + (equalizerPage.bandIndex + 1) + " · " + equalizerPage.band.type.text
                    color: Look.t.text_primary
                    font.pixelSize: Look.fsLead
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                PushButton {
                    objectName: "tameProximityButton"
                    text: "Tame mud (160 Hz)"
                    look: "soft"
                    Accessible.name: "Tame proximity and mud around 160 Hz"
                    Accessible.description: "Enables a gentle -4.5 dB dynamic cut on the 160 Hz band without changing your other EQ bands."
                    Hint { text: "Enables a gentle -4.5 dB dynamic cut on the 160 Hz band without changing your other EQ bands." }
                    onClicked: equalizerPage.ui.tameProximityMud()
                }
                Toggle {
                    objectName: "bandDynamicToggle"
                    proxy: equalizerPage.band.dynamicEnabled
                    text: "Dynamic"
                    visible: proxy.shown
                }
                IconBtn {
                    glyph: equalizerPage.m.glyphs.previous
                    label: "Prev"
                    hint: "Previous EQ band"
                    filled: true
                    onClicked: equalizerPage.ui.stepBand(-1)
                }
                IconBtn {
                    glyph: equalizerPage.m.glyphs.next
                    label: "Next"
                    hint: "Next EQ band"
                    filled: true
                    onClicked: equalizerPage.ui.stepBand(1)
                }
                Toggle { proxy: equalizerPage.band.enabled; Layout.leftMargin: 6 }
            }
            // One row while the gain fader keeps room beside the fields; two on a narrow page.
            GridLayout {
                objectName: "bandEditorRow"
                readonly property bool oneRow: width >= gainRow.implicitWidth + columnSpacing + fieldsRow.implicitWidth
                columns: oneRow ? 2 : 1
                columnSpacing: 18
                rowSpacing: 10
                Layout.fillWidth: true
                RowLayout {
                    id: gainRow
                    spacing: 8
                    Layout.fillWidth: true
                    Caption { text: "Type"; font.pixelSize: Look.fsCaption }
                    Picker { m: equalizerPage.m; proxy: equalizerPage.band.type; implicitWidth: 140 }
                    Caption { text: "Gain"; font.pixelSize: Look.fsCaption; Layout.leftMargin: 8 }
                    Fader {
                        objectName: "bandGainFader"
                        proxy: equalizerPage.band.gain
                        unit: 0.1
                        // A drag lands on half decibels, which the shortest fader can tell
                        // apart; the arrow keys and the graph set the tenths between.
                        snap: 0.5
                        implicitWidth: 90
                        Layout.minimumWidth: 80
                        Layout.fillWidth: true
                    }
                    ValueBox {
                        objectName: "gainBox"
                        m: equalizerPage.m
                        proxy: equalizerPage.band.gain
                        display: equalizerPage.band.gainLabel
                        unit: "dB"
                        implicitWidth: 76
                    }
                }
                RowLayout {
                    id: fieldsRow
                    spacing: 8
                    Caption { text: "Freq"; font.pixelSize: Look.fsCaption }
                    ValueBox { m: equalizerPage.m; proxy: equalizerPage.band.frequency; implicitWidth: 76 }
                    Caption { text: "Width Q"; font.pixelSize: Look.fsCaption; visible: equalizerPage.band.q.shown; Layout.leftMargin: 6 }
                    ValueBox {
                        m: equalizerPage.m
                        proxy: equalizerPage.band.q
                        visible: proxy.shown
                        opacity: proxy.enabled || Look.t.highContrast ? 1 : 0.45
                        implicitWidth: 56
                    }
                    Caption { text: "Slope"; font.pixelSize: Look.fsCaption; visible: equalizerPage.band.slope.shown; Layout.leftMargin: 6 }
                    Picker {
                        m: equalizerPage.m
                        proxy: equalizerPage.band.slope
                        visible: proxy.shown
                        implicitWidth: 120
                    }
                }
            }
            // Dynamic EQ sliders appear only when dynamic mode is enabled on the selected band.
            GridLayout {
                id: dynamicRow
                objectName: "bandDynamicRow"
                visible: equalizerPage.band.dynamicThreshold.shown
                readonly property bool oneRow: width >= dynMainRow.implicitWidth + columnSpacing + dynTimingRow.implicitWidth
                columns: oneRow ? 2 : 1
                columnSpacing: 18
                rowSpacing: 8
                Layout.fillWidth: true
                RowLayout {
                    id: dynMainRow
                    spacing: 8
                    Layout.fillWidth: true
                    Caption { text: "Thresh"; font.pixelSize: Look.fsCaption }
                    Fader {
                        objectName: "bandDynamicThresholdFader"
                        proxy: equalizerPage.band.dynamicThreshold
                        snap: 1.0
                        implicitWidth: 72
                        Layout.minimumWidth: 64
                        Layout.fillWidth: true
                    }
                    ValueBox {
                        objectName: "bandDynamicThresholdBox"
                        m: equalizerPage.m
                        proxy: equalizerPage.band.dynamicThreshold
                        unit: "dB"
                        implicitWidth: 72
                    }
                    Caption { text: "Range"; font.pixelSize: Look.fsCaption; Layout.leftMargin: 6 }
                    Fader {
                        objectName: "bandDynamicRangeFader"
                        proxy: equalizerPage.band.dynamicRange
                        snap: 0.5
                        implicitWidth: 72
                        Layout.minimumWidth: 64
                        Layout.fillWidth: true
                    }
                    ValueBox {
                        objectName: "bandDynamicRangeBox"
                        m: equalizerPage.m
                        proxy: equalizerPage.band.dynamicRange
                        unit: "dB"
                        implicitWidth: 72
                    }
                }
                RowLayout {
                    id: dynTimingRow
                    spacing: 8
                    Caption { text: "Attack"; font.pixelSize: Look.fsCaption }
                    ValueBox {
                        objectName: "bandDynamicAttackBox"
                        m: equalizerPage.m
                        proxy: equalizerPage.band.dynamicAttack
                        unit: "ms"
                        implicitWidth: 68
                    }
                    Caption { text: "Release"; font.pixelSize: Look.fsCaption; Layout.leftMargin: 6 }
                    ValueBox {
                        objectName: "bandDynamicReleaseBox"
                        m: equalizerPage.m
                        proxy: equalizerPage.band.dynamicRelease
                        unit: "ms"
                        implicitWidth: 72
                    }
                }
            }
            // What the band does to the voice where it sits, in one sentence.
            StatusText {
                objectName: "bandHint"
                text: equalizerPage.band.hint.text
                wrapMode: Text.Wrap
                elide: Text.ElideNone
                Layout.fillWidth: true
            }
        }
    }

    // Under the graph: what calibration found, a mark beside the words, then how each line is drawn.
    // Short of room the legend goes under the words and wraps there.
    GridLayout {
        id: eqFooter
        objectName: "eqFooter"
        readonly property bool oneLine: (eqStatus.visible ? eqStatus.implicitWidth + columnSpacing : 0)
                                        + legendRow.naturalWidth <= width
        columns: oneLine ? 2 : 1
        columnSpacing: 24
        rowSpacing: 6
        Layout.fillWidth: true
        Layout.leftMargin: 4
        Layout.rightMargin: 4
        RowLayout {
            id: eqStatus
            objectName: "eqStatus"
            readonly property var proxy: equalizerPage.eq.diagnostics
            readonly property string state_: Look.statusState(proxy)
            spacing: 6
            visible: proxy.shown && equalizerPage.calibrated
            Layout.fillWidth: true
            StatusMark {
                objectName: "diagnosticsMark"
                state_: eqStatus.state_
                color: Look.t["status_" + eqStatus.state_ + "_text"] ?? Look.t.text_muted
            }
            Text {
                id: statusWords
                objectName: "eqStatusWords"
                textFormat: Text.PlainText
                text: eqStatus.proxy.text
                color: Look.t["status_" + eqStatus.state_ + "_text"] ?? Look.t.text_muted
                font.pixelSize: Look.fsCaption
                elide: Text.ElideRight
                Layout.fillWidth: true
                Accessible.role: Accessible.StaticText
                Accessible.name: eqStatus.proxy.name !== "" ? eqStatus.proxy.name + ": " + text : text
                Accessible.description: eqStatus.proxy.toolTip
                Hint { text: Scene.hintFor(statusWords, eqStatus.proxy.toolTip) }
            }
        }
        Item { visible: !eqStatus.visible && eqFooter.oneLine; implicitHeight: 1; Layout.fillWidth: true }
        Flow {
            id: legendRow
            objectName: "legendRow"
            // The entries' width on one line, which decides where the legend goes.
            property int entriesChanged: 0
            readonly property real naturalWidth: {
                entriesChanged
                let total = 0
                for (let i = 0; i < legendEntries.count; ++i) {
                    const entry = legendEntries.itemAt(i)
                    total += (i > 0 ? spacing : 0) + (entry ? entry.implicitWidth : 0)
                }
                return total
            }
            spacing: 24
            Layout.fillWidth: !eqFooter.oneLine
            Layout.preferredWidth: eqFooter.oneLine ? naturalWidth : -1
            Layout.alignment: Qt.AlignVCenter
            Repeater {
                id: legendEntries
                // The analyser is drawn behind every view, but only while the stream runs.
                model: equalizerPage.running ? [equalizerPage.eq.analyserLegend].concat(equalizerPage.view.legend)
                                             : equalizerPage.view.legend
                onItemAdded: legendRow.entriesChanged++
                onItemRemoved: legendRow.entriesChanged++
                delegate: Row {
                    id: entry
                    objectName: "legendEntry"
                    required property var modelData
                    readonly property string lineStyle: modelData.lineStyle
                    readonly property string text: modelData.text
                    readonly property color sample: ({
                        solid: Look.t.data_curve,
                        dashed: Look.t.data_text,
                        dotted: Look.t.data_text_muted,
                        dot: equalizerPage.bandColor,
                        ring: Look.t.data_marker,
                        fill: Look.t.analyser_fill
                    })[lineStyle]
                    spacing: 7
                    // The line drawn as the graph draws it: whole, in dashes, in dots, a handle's dot, or the analyser's area.
                    Item {
                        width: 16
                        height: entryText.height
                        Row {
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 2
                            Repeater {
                                model: ({ solid: 1, dashed: 3, dotted: 4, dot: 1, ring: 1, fill: 1 })[entry.lineStyle]
                                delegate: Rectangle {
                                    readonly property bool round: entry.lineStyle === "dot" || entry.lineStyle === "ring"
                                    readonly property bool area: entry.lineStyle === "fill"
                                    width: ({ solid: 16, dashed: 4, dotted: 2, dot: 8, ring: 8, fill: 16 })[entry.lineStyle]
                                    height: round || area ? 8 : 2
                                    radius: round ? 4 : entry.lineStyle === "dotted" ? 1 : 0
                                    // A ring is open, as the graph draws an Auto-EQ band's mark.
                                    color: entry.lineStyle === "ring" || area ? "transparent" : entry.sample
                                    border.width: entry.lineStyle === "ring" ? 1.5 : 0
                                    border.color: entry.sample
                                    // The analyser's area fades toward the floor, under its soft top edge.
                                    gradient: area ? areaFade : null
                                    Gradient {
                                        id: areaFade
                                        GradientStop { position: 0; color: Qt.alpha(entry.sample, 0.6) }
                                        GradientStop { position: 1; color: Qt.alpha(entry.sample, 0.12) }
                                    }
                                    Rectangle {
                                        visible: parent.area
                                        width: parent.width
                                        height: 1.5
                                        color: Look.t.analyser_line
                                    }
                                }
                            }
                        }
                    }
                    Caption {
                        id: entryText
                        text: entry.text
                        font.pixelSize: Look.fsCaption
                    }
                }
            }
        }
    }
}
