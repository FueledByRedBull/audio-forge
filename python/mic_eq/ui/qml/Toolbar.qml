// Toolbar: the route, the mode, Mute, the levels, the latency and the transport in one row.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

Rectangle {
    id: toolbar
    objectName: "toolbar"
    // The shared model, and whether the audio runs.
    required property var m
    required property bool running
    // Where the sidebar ends, so the pickers can start there.
    required property real sidebarEnd
    readonly property int gap: 10
    // The pane's inset from the window and the row's inset in the pane: full, and narrow so
    // a narrow row keeps its room.
    readonly property int fullInset: 10
    readonly property int narrowInset: 4
    readonly property int fullLeftPad: 18
    readonly property int fullRightPad: 16
    readonly property int narrowPad: 10
    // The toolbar meters keep their size whatever they read, so the row does not shift.
    readonly property int meterFullPadX: 8
    readonly property real readoutLabelWidth: Math.ceil(Math.max(clipMetrics.width, outMetrics.width)) + 8
    readonly property real readoutValueWidth: Math.ceil(valueMetrics.width) + 2
    readonly property int readoutBarWidth: !toolbar.full ? 60
        : (toolbar.width >= toolbar.fullWidth + 72 ? 112 : 84)
    readonly property real readoutWidth: readoutLabelWidth + 76 + readoutValueWidth + 12 + 2 * meterFullPadX
    // The chevron's room, with its two gaps less its negative margins; none when hidden.
    readonly property real routeWidth: route.visible
        ? route.implicitWidth + 2 * gap + route.Layout.leftMargin + route.Layout.rightMargin : 0
    // The row with every part shown, at the full insets. In less room the brand, the mode's
    // key word, the dB readings and the latency caption give way.
    readonly property real fullWidth: 2 * fullInset + fullLeftPad + fullRightPad
        + 10 * gap + brand.implicitWidth + 2 * toolbar.pickerMinimum + routeWidth + refresh.implicitWidth
        + modeKey.width + 6 + modeMetrics.width + 36
        + muteButton.implicitWidth + toolbar.readoutWidth
        + Math.max(latencyFigure.implicitWidth, latencyCaption.implicitWidth)
        + 1 + transport.implicitWidth + reasonWidth
    readonly property bool full: fullWidth <= width
    readonly property bool showGroupDividers: full && width >= fullWidth + 44
    // A device picker's width with every part shown; the pickers reach their preferred
    // width before the brand widens to line up with the sidebar.
    readonly property int pickerMinimum: 140
    readonly property int pickerPreferred: 236
    // Measured on one line, so the reason's own wrapping cannot feed back into the layout. The
    // laid-out line can run a pixel past the metric, which would wrap its last word.
    readonly property real reasonWidth: startBlocked.visible ? Math.ceil(reasonMetrics.width) + 2 : 0
    anchors.left: parent.left
    anchors.right: parent.right
    anchors.top: parent.top
    // The bar is a rounded pane inset from the window edges, taller only when large text
    // makes the stacked meters taller than the usual height.
    height: island.y + Math.max(58, toolRow.implicitHeight + 12) + 1
    color: "transparent"
    TextMetrics { id: clipMetrics; text: "CLIP"; font.pixelSize: Look.fsCaption; font.weight: Font.DemiBold }
    TextMetrics { id: outMetrics; text: "OUT"; font.pixelSize: Look.fsCaption; font.weight: Font.DemiBold }
    // Tracked as the reading is drawn, or its last letters are cut.
    TextMetrics {
        id: valueMetrics
        text: "no signal"
        font.pixelSize: Look.fsBody
        font.weight: Font.DemiBold
        font.letterSpacing: Look.tracking(Look.fsBody)
    }
    // A dark rim just outside the pane, so its edge holds against the ground.
    Rectangle {
        x: island.x - 1
        y: island.y - 1
        width: island.width + 2
        height: island.height + 2
        radius: island.radius + 1
        color: "transparent"
        border.color: Look.t.toolbar_rim
    }
    Rectangle {
        id: island
        objectName: "toolbarPane"
        // A narrow bar keeps its inset small, so the row keeps its room.
        x: toolbar.full ? toolbar.fullInset : toolbar.narrowInset
        y: x
        width: parent.width - 2 * x
        // One pixel short of the bottom, so the rim stays inside the bar.
        height: parent.height - y - 1
        radius: Look.t.radiusToolbar
        border.color: Look.t.toolbar_edge
        gradient: Gradient {
            GradientStop { position: 0; color: Look.t.toolbar_top }
            GradientStop { position: 1; color: Look.t.toolbar_bottom }
        }
        // Subtle horizontal optical specular catchline matching Panel.qml and GlassPanel.qml.
        Rectangle {
            objectName: "toolbarHighlight"
            visible: !Look.t.highContrast
            x: island.radius
            y: 1
            width: Math.max(0, island.width - 2 * island.radius)
            height: 1
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: "transparent" }
                GradientStop { position: 0.15; color: Qt.alpha(Look.t.panel_highlight, 0.75) }
                GradientStop { position: 0.5; color: Look.t.panel_highlight }
                GradientStop { position: 0.85; color: Qt.alpha(Look.t.panel_highlight, 0.75) }
                GradientStop { position: 1.0; color: "transparent" }
            }
        }
    }
    TextMetrics { id: modeKey; text: "Mode"; font.pixelSize: Look.fsBody }
    TextMetrics { id: reasonMetrics; text: startBlocked.text; font: startBlocked.font }
    // The widest choice, bold as a choice that changes the sound is shown.
    TextMetrics {
        id: modeMetrics
        text: toolbar.m.top.mode.items.reduce((wide, item) => item.length > wide.length ? item : wide, "")
        font.pixelSize: Look.fsBody
        font.weight: Font.DemiBold
    }
    RowLayout {
        id: toolRow
        objectName: "toolRow"
        anchors.fill: island
        anchors.leftMargin: toolbar.full ? toolbar.fullLeftPad : toolbar.narrowPad
        anchors.rightMargin: toolbar.full ? toolbar.fullRightPad : toolbar.narrowPad
        spacing: toolbar.gap
        Row {
            id: brand
            objectName: "brand"
            visible: toolbar.full
            spacing: 10
            // With room to spare once the pickers have theirs, the pickers start where the
            // sidebar ends.
            Layout.minimumWidth: implicitWidth
            Layout.preferredWidth: implicitWidth + Math.max(0, Math.min(
                toolbar.width - toolbar.fullWidth - 2 * (toolbar.pickerPreferred - toolbar.pickerMinimum),
                toolbar.sidebarEnd + 10 - island.x - toolRow.anchors.leftMargin - toolbar.gap - implicitWidth))
            // The app mark: an amber tile with a waveform, drawn here so it scales cleanly.
            Rectangle {
                id: brandMark
                objectName: "brandMark"
                width: 24
                height: 24
                radius: 8
                anchors.verticalCenter: parent.verticalCenter
                Accessible.ignored: true
                gradient: Gradient {
                    GradientStop { position: 0; color: Look.t.brand_mark_top }
                    GradientStop { position: 1; color: Look.t.brand_mark_bottom }
                }
                Rectangle {
                    visible: !Look.t.highContrast
                    x: 5
                    y: 1
                    width: parent.width - 10
                    height: 1
                    color: Qt.alpha(Look.t.brand_mark_glyph, 0.35)
                    Accessible.ignored: true
                }
                Repeater {
                    // A dot, then four strokes as a voice's waveform: x, y, width, height,
                    // each 1.5 px thick with round ends.
                    model: [
                        [6.0, 11.25, 2.7, 1.5],
                        [8.4, 8.625, 1.5, 6.75],
                        [10.8, 6.375, 1.5, 11.25],
                        [13.2, 8.25, 1.5, 7.5],
                        [15.6, 10.125, 1.5, 3.75],
                    ]
                    delegate: Rectangle {
                        required property var modelData
                        x: modelData[0]
                        y: modelData[1]
                        width: modelData[2]
                        height: modelData[3]
                        radius: 0.75
                        color: Look.t.brand_mark_glyph
                    }
                }
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: "AudioForge"
                textFormat: Text.PlainText
                color: Look.t.text_primary
                font.pixelSize: Look.fsLead + 1
                font.weight: Font.DemiBold
            }
        }
        Picker {
            m: toolbar.m
            proxy: toolbar.m.top.input
            raised: true
            glyph: Look.hasIcons ? toolbar.m.glyphs.mic : ""
            Layout.fillWidth: true
            Layout.preferredWidth: toolbar.pickerPreferred
            Layout.maximumWidth: 340
            // The pickers give up width first; a cut name is whole in the tooltip.
            Layout.minimumWidth: toolbar.full ? toolbar.pickerMinimum : 100
        }
        // The signal runs from the microphone to the output (passive directional chevron, never boxed like a button).
        Item {
            id: route
            objectName: "routeChevron"
            visible: Look.hasIcons
            implicitWidth: 14
            implicitHeight: 18
            // Closer to the pickers than the gap between other parts, as it joins them.
            Layout.leftMargin: -4
            Layout.rightMargin: -4
            Accessible.ignored: true
            Text {
                anchors.centerIn: parent
                text: toolbar.m.glyphs.next
                textFormat: Text.PlainText
                font.family: Look.t.iconFont
                font.pixelSize: Look.fsCaption
                color: Look.t.text_dim
                Accessible.ignored: true
            }
        }
        Picker {
            m: toolbar.m
            proxy: toolbar.m.top.output
            raised: true
            glyph: Look.hasIcons ? toolbar.m.glyphs.speaker : ""
            Layout.fillWidth: true
            Layout.preferredWidth: toolbar.pickerPreferred
            Layout.maximumWidth: 340
            Layout.minimumWidth: toolbar.full ? toolbar.pickerMinimum : 100
        }
        IconBtn { id: refresh; proxy: toolbar.m.top.refresh; glyph: toolbar.m.glyphs.refresh; label: "Refresh"; framed: true }
        Rectangle {
            visible: toolbar.showGroupDividers && !Look.t.highContrast
            implicitWidth: 1
            implicitHeight: 20
            color: Look.t.panel_edge
            Accessible.ignored: true
        }
        Picker {
            m: toolbar.m
            proxy: toolbar.m.top.mode
            raised: true
            key: toolbar.full ? "Mode" : ""
            alert: toolbar.m.top.mode.index > 0
            implicitWidth: (key !== "" ? modeKey.width + 6 : 0) + modeMetrics.width + 36
        }
        // The levels and the latency sit between Mute and Start, so one slip cannot hit both.
        MuteBtn { id: muteButton; proxy: toolbar.m.top.mute }
        Rectangle {
            visible: toolbar.showGroupDividers && !Look.t.highContrast
            implicitWidth: 1
            implicitHeight: 20
            color: Look.t.panel_edge
            Accessible.ignored: true
        }
        // IN over OUT inside a recessed studio meter capsule, so both read as one pair.
        Rectangle {
            id: meterCapsule
            objectName: "meterCapsule"
            readonly property int padX: toolbar.full ? toolbar.meterFullPadX : 2
            readonly property int padY: toolbar.full ? 3 : 2
            implicitWidth: meterGrid.implicitWidth + 2 * padX
            implicitHeight: meterGrid.implicitHeight + 2 * padY
            radius: Look.t.radiusToolbarControl
            color: Look.t.highContrast ? "transparent" : Look.t.data_surface
            border.width: Look.t.highContrast ? 0 : 1
            border.color: Look.t.panel_edge
            GridLayout {
                id: meterGrid
                objectName: "meterGrid"
                anchors.centerIn: parent
                columns: 1
                rowSpacing: 2
                Repeater {
                    model: toolbar.m.meters
                    delegate: LevelReadout {
                        required property var modelData
                        required property int index
                        meter: modelData
                        label: index === 0 ? "IN" : "OUT"
                        valueShown: toolbar.full
                        labelWidth: toolbar.readoutLabelWidth
                        barWidth: toolbar.readoutBarWidth
                        valueWidth: toolbar.readoutValueWidth
                    }
                }
            }
        }
        Item {
            implicitWidth: latencyColumn.implicitWidth
            implicitHeight: latencyColumn.implicitHeight
            Hint { text: toolbar.m.top.latency.toolTip }
            Column {
                id: latencyColumn
                Text {
                    id: latencyFigure
                    text: toolbar.m.top.latency.text
                    textFormat: Text.PlainText
                    color: Look.t.text_primary
                    font.pixelSize: Look.fsLead
                    font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                    Accessible.role: Accessible.StaticText
                    Accessible.name: (toolbar.m.top.latency.data.measured ? "Latency" : "Latency, not measured") + ": " + text
                }
                Text {
                    id: latencyCaption
                    visible: toolbar.full
                    text: toolbar.m.top.latency.data.measured ? "Route delay"
                        : (toolbar.running ? "DSP estimate" : "Route delay")
                    textFormat: Text.PlainText
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    font.weight: Font.Medium
                    Accessible.ignored: true
                }
            }
        }
        Item {
            Layout.fillWidth: true
            // A row that fits keeps the reason on one line. In a narrow window it wraps onto two
            // lines rather than vanish; cut short with large text, it is whole in the tooltip.
            Layout.minimumWidth: toolbar.full ? toolbar.reasonWidth : Math.min(toolbar.reasonWidth, 80)
            implicitWidth: toolbar.reasonWidth
            implicitHeight: startBlocked.height
            StatusText {
                id: startBlocked
                objectName: "startBlockedReason"
                visible: toolbar.m.overview.state === "no_mic" && !toolbar.running
                text: toolbar.m.startBlockedReason
                width: Math.min(toolbar.reasonWidth, parent.width)
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                horizontalAlignment: Text.AlignRight
                font.pixelSize: Look.fsCaption
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
                tip: truncated ? text : ""
            }
        }
        Rectangle {
            implicitWidth: 1
            implicitHeight: 24
            color: Look.t.border_strong
        }
        // Start is amber and Stop a light neutral, each lit from above, with a play or stop
        // mark before the word, so the two differ by shape and lightness, not hue alone.
        Btn {
            id: transport
            objectName: "transport"
            proxy: toolbar.running ? toolbar.m.top.stop : toolbar.m.top.start
            text: toolbar.running ? "Stop" : "Start"
            implicitWidth: Math.max(92, contentItem.implicitWidth + 32)
            implicitHeight: 34
            Accessible.name: proxy.text
            background: Rectangle {
                id: transportBack
                // Pressed sinks the face; where motion is reduced it darkens instead.
                readonly property bool tinted: transport.pressed && Look.reducedMotion
                radius: Look.t.radiusToolbarControl
                scale: transport.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
                Behavior on scale {
                    enabled: !Look.reducedMotion
                    SpringAnimation {
                        objectName: "transportPressSpring"
                        spring: Look.t.springPress.spring
                        damping: Look.t.springPress.damping
                        mass: Look.t.springPress.mass
                        epsilon: Look.t.springPress.epsilon
                    }
                }
                color: transport.hcDisabled ? Look.t.action_disabled_surface : "transparent"
                border.color: transport.hcDisabled ? Look.t.action_disabled_border : "transparent"
                Gradient {
                    id: transportFill
                    GradientStop { position: 0; color: toolbar.running ? Look.t.stop_top : Look.t.start_top }
                    GradientStop { position: 1; color: toolbar.running ? Look.t.stop_bottom : Look.t.start_bottom }
                }
                gradient: transport.hcDisabled ? null : transportFill
                Rectangle {
                    objectName: "transportHighlight"
                    visible: !transport.hcDisabled && !Look.t.highContrast
                    x: parent.radius
                    y: 1
                    width: Math.max(0, parent.width - 2 * parent.radius)
                    height: 1
                    color: toolbar.running ? Qt.alpha(Look.t.stop_top, 0.7) : Qt.alpha(Look.t.brand_mark_glyph, 0.42)
                    Accessible.ignored: true
                }
                // Hover lifts the face a little, whichever it is.
                Rectangle {
                    anchors.fill: parent
                    radius: parent.radius
                    color: Look.t.transport_hover
                    visible: transport.hovered && !transportBack.tinted
                }
                Rectangle {
                    objectName: "transportPressTint"
                    anchors.fill: parent
                    radius: parent.radius
                    color: Look.t.transport_pressed
                    visible: transportBack.tinted
                }
                Rectangle {
                    objectName: "transportHcPressOutline"
                    anchors.fill: parent
                    anchors.margins: 2
                    radius: Math.max(0, parent.radius - 2)
                    color: "transparent"
                    border.width: 2
                    border.color: toolbar.running ? Look.t.text_on_stop : Look.t.text_on_accent
                    visible: transport.pressed && !transport.hcDisabled && Look.t.highContrast
                }
                FocusRing { control: transport }
            }
            contentItem: Item {
                implicitWidth: transportFace.implicitWidth
                implicitHeight: transportFace.implicitHeight
                Row {
                    id: transportFace
                    anchors.centerIn: parent
                    spacing: 7
                    readonly property color ink: transport.hcDisabled ? Look.t.action_disabled_text
                        : toolbar.running ? Look.t.text_on_stop : Look.t.text_on_accent
                    Item {
                        width: 12
                        height: 12
                        anchors.verticalCenter: parent.verticalCenter
                        Rectangle {
                            objectName: "stopMark"
                            visible: toolbar.running
                            x: 2.5
                            y: 2.5
                            width: 7
                            height: 7
                            radius: 1.5
                            color: transportFace.ink
                        }
                        Canvas {
                            objectName: "playMark"
                            visible: !toolbar.running
                            anchors.fill: parent
                            readonly property color ink: transportFace.ink
                            onInkChanged: requestPaint()
                            onPaint: {
                                const g = getContext("2d")
                                g.reset()
                                g.fillStyle = ink
                                g.beginPath()
                                g.moveTo(3, 1.5)
                                g.lineTo(10.5, 6)
                                g.lineTo(3, 10.5)
                                g.closePath()
                                g.fill()
                            }
                        }
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: transport.text
                        textFormat: Text.PlainText
                        color: transportFace.ink
                        font.pixelSize: Look.fsBody
                        font.weight: Font.DemiBold
                    }
                }
            }
        }
    }
}
