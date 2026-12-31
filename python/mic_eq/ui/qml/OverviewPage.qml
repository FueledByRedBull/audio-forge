// Overview page: the state in words inside a sculpted hero banner, what was checked, the live
// oscilloscope level ribbon, the equalizer preview, the studio control deck and shortcuts.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

Page {
    id: overviewPage
    objectName: "overviewPage"
    // The shared model, the bridge (for the level history), whether the audio runs and whether
    // the window is wide.
    required property var m
    required property QuickBridge ui
    required property bool running
    required property bool wide
    readonly property var ov: m.overview
    readonly property var chainRows: (m && m.sidebar && m.sidebar.chain) ? m.sidebar.chain : []
    readonly property int totalStagesCount: chainRows.length > 0 ? chainRows.length : 8
    readonly property int activeStagesCount: {
        let count = 0
        for (let i = 0; i < chainRows.length; ++i) {
            const row = chainRows[i]
            if (!row || !row.toggle || row.toggle.checked)
                count += 1
        }
        return count
    }
    readonly property bool inspecting: (m && m.inspector) ? !!m.inspector.shown : false
    readonly property var v130: (m && m.v130) ? m.v130 : null
    readonly property string transportDisplayText: v130 && v130.processingTransport === "direct_apo"
        ? "Direct APO" : "Virtual cable"
    readonly property bool transportActive: !!v130 && (v130.processingTransport !== "direct_apo" || v130.apoAlive)
    // Dynamically allocate remaining desktop viewport height to Level History and EQ Preview so
    // Overview fills tall screens cleanly without dead bottom space or phantom scrollbars.
    readonly property bool hasBannerExtras: ov.showClippingNotice
        || ov.callersAffected
        || ov.offerRestart
        || ov.offerChooseMicrophone
        || ov.checks.length > 0
    readonly property real fixedChromeHeight: heroCard.implicitHeight
        + (checksBlock.visible ? checksBlock.implicitHeight + spacing : 0)
        + overviewControlDeck.implicitHeight
        + shortcutRow.implicitHeight
        + spacing * 4 + verticalOverhead
    readonly property real basePlotsTotal: (overviewPage.running
        ? (96 + (overviewPage.wide ? 72 : 64))
        : (42 + (overviewPage.wide ? 76 : 68)))
        + (66 + (overviewPage.wide ? 112 : 102))
    readonly property int plotHeightBonus: hasBannerExtras
        ? 0
        : Math.max(0, Math.min(280, Math.floor(overviewPage.height - fixedChromeHeight - basePlotsTotal - 26)))
    readonly property int eqPreviewHeightBonus: Math.round(plotHeightBonus * 0.62)
    readonly property int ribbonHeightBonus: plotHeightBonus - eqPreviewHeightBonus
    function parseDbText(txt: string): real {
        const match = String(txt || "").match(/[-+]?\d+(?:\.\d+)?/)
        return match ? parseFloat(match[0]) : Number.NaN
    }
    readonly property string gainDeltaText: {
        if (!overviewPage.running || !overviewPage.m.meters || overviewPage.m.meters.length < 2)
            return ""
        const inDb = parseDbText(overviewPage.m.meters[0].valueText)
        const outDb = parseDbText(overviewPage.m.meters[1].valueText)
        if (!isFinite(inDb) || !isFinite(outDb))
            return ""
        const diff = outDb - inDb
        const sign = diff > 0.05 ? "+" : (diff < -0.05 ? "\u2212" : "")
        return "\u0394 " + sign + Math.abs(diff).toFixed(1) + " dB"
    }
    spacing: 12

    // Sculpted hero status banner: tone-reactive ambient glow, state sentence, telemetry strip,
    // and contextual notices or recovery actions.
    Surface {
        id: heroCard
        objectName: "overviewHeroCard"
        pad: 14
        spacing: 8
        Layout.fillWidth: true
        // Kept off the ColumnLayout default content so the ambient glow fills the whole card
        // strictly between the Surface background and the foreground controls.
        readonly property Item _ambientGlow: Canvas {
            id: heroGlow
            parent: heroCard
            z: 0
            anchors.fill: parent
            visible: !Look.t.highContrast
            Accessible.ignored: true
            property color glowColor: ({
                ok: Look.t.status_ok_dot,
                warn: Look.t.status_warn_text,
                bad: Look.t.status_bad_text,
                mute: Look.t.mute,
                callers: Look.t.callers_affected
            })[overviewPage.ov.tone] ?? Look.t.pane_glow
            Behavior on glowColor { ColorAnimation { duration: Look.t.motionStatus } }
            Component.onCompleted: {
                if (heroHeader.parent)
                    heroHeader.parent.z = 1
            }
            onGlowColorChanged: requestPaint()
            onVisibleChanged: if (visible) requestPaint()
            onPaint: {
                const ctx = getContext("2d")
                ctx.reset()
                if (width <= 0 || height <= 0)
                    return
                const r = Look.t.radiusCard
                ctx.beginPath()
                ctx.roundedRect(0, 0, width, height, r, r)
                ctx.clip()
                const peakAlpha = Math.min(0.13, glowColor.a > 0 ? Math.min(0.13, glowColor.a) : 0.13)
                const inner = Qt.rgba(glowColor.r, glowColor.g, glowColor.b, peakAlpha)
                const outer = Qt.rgba(glowColor.r, glowColor.g, glowColor.b, 0)
                const squash = 0.56
                const rx = Math.max(260, width * 0.42)
                ctx.save()
                ctx.translate(width * 0.08, -height * 0.18)
                ctx.scale(1, squash)
                const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, rx)
                grad.addColorStop(0, inner)
                grad.addColorStop(0.55, Qt.rgba(glowColor.r, glowColor.g, glowColor.b, peakAlpha * 0.35))
                grad.addColorStop(1, outer)
                ctx.fillStyle = grad
                ctx.fillRect(-rx, -rx, rx * 2, rx * 2)
                ctx.restore()
            }
        }

        RowLayout {
            id: heroHeader
            spacing: 16
            Layout.fillWidth: true

            ColumnLayout {
                spacing: 3
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignVCenter
                RowLayout {
                    spacing: 12
                    Layout.fillWidth: true
                    Item {
                        implicitWidth: 20
                        implicitHeight: 20
                        Layout.alignment: Qt.AlignTop
                        Layout.topMargin: Math.max(0, (headline.font.pixelSize * 1.25 - 20) / 2)
                        Accessible.ignored: true
                        // A soft halo once there is a state to tell.
                        Rectangle {
                            visible: !statusDot.idle
                            anchors.fill: parent
                            radius: width / 2
                            color: Qt.rgba(statusDot.color.r, statusDot.color.g, statusDot.color.b, 0.14)
                        }
                        // Idle is an open ring; fine a disc, an issue a triangle, a fault or lost
                        // callers a diamond, muted a square.
                        Canvas {
                            id: statusDot
                            objectName: "overviewToneDot"
                            property color color: ({
                                ok: Look.t.status_ok_text,
                                warn: Look.t.status_warn_text,
                                bad: Look.t.status_bad_text,
                                mute: Look.t.mute,
                                callers: Look.t.callers_affected
                            })[overviewPage.ov.tone] ?? Look.t.control_edge
                            readonly property string tone: overviewPage.ov.tone
                            readonly property bool idle: !["ok", "warn", "bad", "mute", "callers"].includes(tone)
                            anchors.centerIn: parent
                            width: idle ? 16 : 11
                            height: width
                            Behavior on color { ColorAnimation { duration: Look.t.motionStatus } }
                            onColorChanged: requestPaint()
                            onIdleChanged: requestPaint()
                            onToneChanged: requestPaint()
                            onPaint: {
                                const ctx = getContext("2d")
                                const s = width
                                ctx.reset()
                                ctx.fillStyle = color
                                ctx.strokeStyle = color
                                ctx.beginPath()
                                if (idle) {
                                    ctx.lineWidth = 2
                                    ctx.arc(s / 2, s / 2, s / 2 - 1, 0, 2 * Math.PI)
                                    ctx.stroke()
                                    return
                                }
                                if (tone === "warn") {
                                    ctx.moveTo(s / 2, 0)
                                    ctx.lineTo(s, s)
                                    ctx.lineTo(0, s)
                                } else if (tone === "bad" || tone === "callers") {
                                    ctx.moveTo(s / 2, 0)
                                    ctx.lineTo(s, s / 2)
                                    ctx.lineTo(s / 2, s)
                                    ctx.lineTo(0, s / 2)
                                } else if (tone === "mute") {
                                    ctx.rect(0.5, 0.5, s - 1, s - 1)
                                } else {
                                    ctx.arc(s / 2, s / 2, s / 2, 0, 2 * Math.PI)
                                }
                                ctx.closePath()
                                ctx.fill()
                            }
                        }
                    }
                    Heading {
                        id: headline
                        objectName: "overviewHeadline"
                        text: overviewPage.ov.headline
                        color: overviewPage.ov.callersAffected ? Look.t.callers_affected_text : Look.t.text_primary
                        font.pixelSize: Look.fsDisplay
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                        Accessible.role: Accessible.StaticText
                        Accessible.name: text
                        onTextChanged: settle.restart()
                        NumberAnimation on opacity {
                            id: settle
                            from: 0.35
                            to: 1
                            duration: Look.t.motionStatus
                            easing.type: Easing.OutCubic
                        }
                    }
                }
                StatusText {
                    objectName: "overviewDetail"
                    text: overviewPage.ov.detail
                    font.pixelSize: Look.fsBody
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                    Layout.leftMargin: 32
                }
            }

            // Compact studio telemetry strip balancing the wide hero header (non-duplicated with toolbar).
            Row {
                visible: overviewPage.wide
                spacing: 8
                Layout.alignment: Qt.AlignVCenter
                Accessible.ignored: true

                Rectangle {
                    implicitWidth: Math.max(106, chainMetricCol.implicitWidth + 24)
                    implicitHeight: 42
                    radius: Look.t.radiusControl
                    color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.78)
                    border.width: Look.t.highContrast ? 1 : 0
                    border.color: Look.t.panel_edge
                    Accessible.ignored: true
                    Column {
                        id: chainMetricCol
                        anchors.centerIn: parent
                        spacing: 1
                        Text {
                            textFormat: Text.PlainText
                            text: "Chain"
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                            Accessible.ignored: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: overviewPage.activeStagesCount + " / " + overviewPage.totalStagesCount + " active"
                            color: Look.t.text_primary
                            font.pixelSize: Look.fsBody
                            font.weight: Font.DemiBold
                            font.features: { "tnum": 1 }
                            Accessible.ignored: true
                        }
                    }
                }

                Rectangle {
                    visible: overviewPage.v130 !== null
                    implicitWidth: Math.max(108, transportMetricCol.implicitWidth + 24)
                    implicitHeight: 42
                    radius: Look.t.radiusControl
                    color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.78)
                    border.width: Look.t.highContrast ? 1 : 0
                    border.color: Look.t.panel_edge
                    Accessible.ignored: true
                    Column {
                        id: transportMetricCol
                        anchors.centerIn: parent
                        spacing: 1
                        Text {
                            textFormat: Text.PlainText
                            text: "Transport"
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                            Accessible.ignored: true
                        }
                        Row {
                            spacing: 6
                            Rectangle {
                                width: 6
                                height: 6
                                radius: 3
                                anchors.verticalCenter: parent.verticalCenter
                                color: overviewPage.transportActive ? Look.t.status_ok_dot : Look.t.status_warn_text
                                Behavior on color { ColorAnimation { duration: Look.t.motionStatus } }
                                Accessible.ignored: true
                            }
                            Text {
                                textFormat: Text.PlainText
                                text: overviewPage.transportDisplayText
                                color: Look.t.text_primary
                                font.pixelSize: Look.fsBody
                                font.weight: Font.DemiBold
                                Accessible.ignored: true
                            }
                        }
                    }
                }
            }
        }

        // Quiet v1.30 status strip: hidden when idle and default-off (zero extra pixels).
        Flow {
            id: v130Strip
            objectName: "overviewV130Strip"
            readonly property var v: overviewPage.m.v130 ?? null
            readonly property bool hasUsedBy: !!v && v.usedByText !== ""
            readonly property bool hasRoute: !!v && v.activeRouteSummary !== ""
            readonly property bool active: hasUsedBy || hasRoute
            visible: active
            opacity: active ? 1 : 0
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 32
            Layout.topMargin: active ? 2 : 0
            Behavior on opacity {
                NumberAnimation { duration: Look.t.motionStatus; easing.type: Easing.OutCubic }
            }
            Rectangle {
                id: usedByChip
                objectName: "overviewUsedByChip"
                visible: v130Strip.hasUsedBy
                implicitWidth: usedByLabel.implicitWidth + 16
                implicitHeight: 22
                radius: height / 2
                color: Look.t.highContrast ? Look.t.pill_surface : Qt.alpha(Look.t.data_surface, 0.85)
                border.width: Look.t.highContrast ? 1 : 0
                border.color: Look.t.pill_edge
                Accessible.role: Accessible.StaticText
                Accessible.name: v130Strip.v ? v130Strip.v.usedByText : ""
                Text {
                    id: usedByLabel
                    anchors.centerIn: parent
                    textFormat: Text.PlainText
                    text: v130Strip.v ? v130Strip.v.usedByText : ""
                    color: Look.t.text_primary
                    font.pixelSize: Look.fsCaption
                    Accessible.ignored: true
                }
            }
            Rectangle {
                id: transportChip
                objectName: "overviewTransportChip"
                readonly property bool aecStandby: !!v130Strip.v && v130Strip.v.aecEnabled && !v130Strip.v.aecActive
                readonly property bool aecWarn: !!v130Strip.v && v130Strip.v.aecEnabled && v130Strip.v.aecAuxUnderruns > 0
                readonly property string chipText: {
                    if (!v130Strip.v)
                        return ""
                    const raw = v130Strip.v.activeRouteSummary
                    return aecStandby && raw.indexOf("Echo cancel") >= 0 && raw.indexOf("standby") < 0
                        ? raw.replace("Echo cancel", "Echo cancel \u00b7 standby")
                        : raw
                }
                visible: v130Strip.hasRoute
                implicitWidth: transportLabel.implicitWidth + 16
                implicitHeight: 22
                radius: height / 2
                color: aecWarn ? Look.t.status_warn_surface
                     : (Look.t.highContrast ? Look.t.pill_surface : Qt.alpha(Look.t.data_surface, 0.85))
                border.width: aecWarn || aecStandby || Look.t.highContrast ? 1 : 0
                border.color: aecWarn ? Look.t.status_warn_border
                            : aecStandby ? Look.t.panel_edge : Look.t.pill_edge
                Accessible.role: Accessible.StaticText
                Accessible.name: chipText
                Text {
                    id: transportLabel
                    anchors.centerIn: parent
                    textFormat: Text.PlainText
                    text: transportChip.chipText
                    color: transportChip.aecWarn ? Look.t.status_warn_text
                         : transportChip.aecStandby ? Look.t.text_muted : Look.t.text_primary
                    font.pixelSize: Look.fsCaption
                    font.features: { "tnum": 1 }
                    Accessible.ignored: true
                }
            }
        }

        // The way to where clipping can be fixed, or to leave it for this run.
        Rectangle {
            objectName: "overviewClippingNotice"
            visible: overviewPage.ov.showClippingNotice
            implicitHeight: noticeBody.implicitHeight + 24
            radius: Look.t.radiusControl
            color: Look.t.status_bad_surface
            border.color: Look.t.status_bad_border
            Accessible.role: Accessible.Grouping
            Accessible.name: "Clipping actions"
            Layout.fillWidth: true
            Layout.leftMargin: 32
            Layout.topMargin: 2
            ColumnLayout {
                id: noticeBody
                spacing: 8
                anchors { left: parent.left; right: parent.right; top: parent.top; margins: 12 }
                StatusText {
                    objectName: "overviewSoundSettingsLine"
                    visible: overviewPage.ov.offerSoundSettings
                    text: overviewPage.ov.soundSettingsLine
                    color: Look.t.status_bad_text
                    font.pixelSize: Look.fsCaption
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                StatusText {
                    objectName: "overviewSoundSettingsFailure"
                    visible: text !== ""
                    text: overviewPage.ov.soundSettingsFailure
                    color: Look.t.status_bad_text
                    font.pixelSize: Look.fsBody
                    font.weight: Font.DemiBold
                    wrapMode: Text.Wrap
                    Accessible.role: Accessible.AlertMessage
                    Layout.fillWidth: true
                }
                RowLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    PushButton {
                        objectName: "overviewShowMeHow"
                        visible: overviewPage.ov.offerSoundSettings
                        text: "Show me how"
                        look: "primary"
                        onClicked: overviewPage.ov.openSoundSettings()
                    }
                    PushButton {
                        objectName: "overviewRemindLater"
                        text: "Remind me later"
                        onClicked: overviewPage.ov.dismissNotice()
                    }
                }
            }
        }

        // The words carry the news; the pink fill only repeats it.
        Rectangle {
            objectName: "overviewCallersNotice"
            visible: overviewPage.ov.callersAffected
            Layout.fillWidth: true
            Layout.leftMargin: 32
            Layout.topMargin: 2
            implicitHeight: callersNoticeText.implicitHeight + 16
            radius: Look.t.radiusControl
            color: Look.t.callers_affected_fill
            border.color: Look.t.callers_affected_edge
            Accessible.role: Accessible.AlertMessage
            Accessible.name: callersNoticeText.text
            Text {
                id: callersNoticeText
                objectName: "overviewCallersNoticeText"
                textFormat: Text.PlainText
                x: 8
                y: 8
                width: parent.width - 16
                text: overviewPage.ov.callersLine
                color: Look.t.callers_affected_text
                font.pixelSize: Look.fsBody
                wrapMode: Text.Wrap
                Accessible.ignored: true
            }
        }

        // Callers hear nothing here already, so neither action asks for confirmation.
        ColumnLayout {
            visible: overviewPage.ov.offerRestart || overviewPage.ov.offerChooseMicrophone
            spacing: 6
            Layout.fillWidth: true
            Layout.leftMargin: 32
            Layout.topMargin: 2
            RowLayout {
                spacing: 8
                Btn {
                    objectName: "overviewRestart"
                    visible: overviewPage.ov.offerRestart
                    proxy: overviewPage.m.top.restart
                    look: "primary"
                }
                Btn {
                    objectName: "overviewChooseMicrophone"
                    visible: overviewPage.ov.offerChooseMicrophone
                    proxy: overviewPage.m.top.chooseMicrophone
                }
            }
            Caption {
                objectName: "overviewRestartLine"
                visible: overviewPage.ov.offerRestart
                text: "Stops the audio and starts it again with the same microphone and output."
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            Caption {
                objectName: "overviewChooseMicrophoneLine"
                visible: overviewPage.ov.offerChooseMicrophone
                text: "Pick another microphone from the Input list; the audio starts on it, and it stays your choice."
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }
    }

    // What AudioForge checked, and for a missing microphone the way out. The heading
    // stands over the card; a status after its dot ("All set") reads as a check.
    ColumnLayout {
        id: checksBlock
        readonly property int cut: overviewPage.ov.checksTitle.indexOf(" · ")
        readonly property string heading: cut < 0 ? overviewPage.ov.checksTitle
                                                  : overviewPage.ov.checksTitle.slice(0, cut)
        readonly property string status: cut < 0 ? "" : overviewPage.ov.checksTitle.slice(cut + 3)
        visible: overviewPage.ov.checks.length > 0
        spacing: 4
        Layout.fillWidth: true
        RowLayout {
            spacing: 12
            Layout.leftMargin: 2
            SectionLabel {
                text: checksBlock.heading
                Accessible.role: Accessible.Heading
                Accessible.name: overviewPage.ov.checksTitle
            }
            Row {
                visible: checksBlock.status !== ""
                spacing: 5
                LineIcon {
                    width: 12
                    height: 12
                    grid: 12
                    stroke: Look.t.status_ok_text
                    path: Look.checkPath
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    textFormat: Text.PlainText
                    text: checksBlock.status
                    color: Look.t.status_ok_text
                    font.pixelSize: Look.fsCaption
                    Accessible.ignored: true
                }
            }
        }
        Surface {
            objectName: "overviewChecks"
            pad: 0
            spacing: 0
            Layout.fillWidth: true
            Repeater {
                model: overviewPage.ov.checks
                delegate: Item {
                    id: check
                    required property var modelData
                    required property int index
                    readonly property bool split: modelData.detail !== ""
                    implicitHeight: Math.max(30, checkLine.implicitHeight + 8)
                    Layout.fillWidth: true
                    Rectangle {
                        visible: check.index > 0
                        x: 16
                        width: parent.width - 32
                        height: 1
                        color: Look.t.panel_edge
                    }
                    CheckMark {
                        id: checkMark
                        kind: check.modelData.kind
                        x: 16
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    RowLayout {
                        id: checkLine
                        spacing: 6
                        anchors.left: checkMark.right
                        anchors.leftMargin: 12
                        anchors.right: parent.right
                        anchors.rightMargin: 16
                        anchors.verticalCenter: parent.verticalCenter
                        StatusText {
                            text: check.modelData.label
                            color: check.modelData.kind === "note" ? Look.t.text_muted : Look.t.text_primary
                            font.pixelSize: Look.fsLead
                            wrapMode: Text.Wrap
                            elide: Text.ElideNone
                            Accessible.name: check.modelData.text
                            Layout.maximumWidth: checkLine.width
                        }
                        Text {
                            visible: check.split
                            text: "· " + check.modelData.detail
                            textFormat: Text.PlainText
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsLead
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                            Accessible.ignored: true
                        }
                        Item { visible: !check.split; Layout.fillWidth: true }
                    }
                }
            }
            ColumnLayout {
                visible: overviewPage.ov.state === "no_mic"
                spacing: 10
                Layout.fillWidth: true
                Layout.margins: 16
                Layout.topMargin: 6
                Btn {
                    objectName: "overviewRefresh"
                    proxy: overviewPage.m.top.refresh
                    text: "Refresh audio devices"
                    look: "primary"
                }
                Picker {
                    m: overviewPage.m
                    proxy: overviewPage.m.top.input
                    glyph: Look.hasIcons ? overviewPage.m.glyphs.mic : ""
                    Layout.preferredWidth: 320
                    Layout.maximumWidth: 320
                }
                Caption {
                    text: "Pick your microphone here once it appears, then press Start."
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }
    }

    // Unified live oscilloscope module: header bar with IN/OUT pills over a recessed dark well.
    Surface {
        objectName: "levelRibbonCard"
        pad: 12
        spacing: 4
        Layout.fillWidth: true

        RowLayout {
            spacing: 8
            Layout.fillWidth: true
            StatusText {
                objectName: "ribbonCaption"
                text: overviewPage.ov.ribbonCaption
                color: Look.t.text_primary
                font.pixelSize: Look.fsLead + 1
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            // Tabular live IN / OUT readouts matching the waveform colors (borderless status tags).
            // Keep Caption as a direct child of meterPill (grandchild of heading) for scene queries.
            Repeater {
                model: [[Look.t.signal_in, "IN"], [Look.t.signal_out, "OUT"]]
                delegate: Rectangle {
                    id: meterPill
                    required property var modelData
                    required property int index
                    implicitWidth: 9 + 7 + 6 + meterPillText.implicitWidth + 10
                    implicitHeight: 24
                    radius: height / 2
                    color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.85)
                    border.width: Look.t.highContrast ? 1 : 0
                    border.color: Look.t.panel_edge
                    Rectangle {
                        id: meterPillDot
                        x: 9
                        width: 7
                        height: 7
                        radius: 3.5
                        color: meterPill.modelData[0]
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Caption {
                        id: meterPillText
                        anchors.left: meterPillDot.right
                        anchors.leftMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        text: meterPill.modelData[1] + " " + (overviewPage.running
                            ? overviewPage.m.meters[meterPill.index].valueText
                            : "—")
                        color: meterPill.modelData[0]
                        font.pixelSize: Look.fsBody
                        font.weight: Font.DemiBold
                        font.features: { "tnum": 1 }
                    }
                }
            }
            // Live IN -> OUT gain-difference readout beside the IN / OUT pills.
            Rectangle {
                objectName: "ribbonDeltaPill"
                visible: overviewPage.gainDeltaText !== ""
                implicitWidth: deltaLabel.implicitWidth + 16
                implicitHeight: 24
                radius: height / 2
                color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.72)
                border.width: Look.t.highContrast ? 1 : 0
                border.color: Look.t.panel_edge
                Accessible.role: Accessible.StaticText
                Accessible.name: "Level difference: " + overviewPage.gainDeltaText
                Text {
                    id: deltaLabel
                    anchors.centerIn: parent
                    textFormat: Text.PlainText
                    text: overviewPage.gainDeltaText
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                    Accessible.ignored: true
                }
            }
        }

        // Recessed dark oscilloscope well with two identically oriented upward-rising IN & OUT lanes.
        Rectangle {
            id: ribbonWell
            readonly property int waveHeight: (overviewPage.wide ? 72 : 64) + overviewPage.ribbonHeightBonus
            implicitHeight: overviewPage.running
                ? waveHeight + ribbonInLabel.implicitHeight + ribbonOutLabel.implicitHeight + 14
                : (overviewPage.wide ? 76 : 68) + 6
            radius: Look.t.radiusControl
            color: Look.t.data_surface
            border.color: Look.t.border
            clip: true
            Layout.fillWidth: true

            // Which lane is which: dedicated header/footer strips so waveform peaks never touch text.
            Caption {
                id: ribbonInLabel
                objectName: "ribbonInLabel"
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.topMargin: 5
                anchors.leftMargin: 10
                text: "IN · your microphone"
                color: Look.t.signal_in
                font.pixelSize: Look.fsCaption
                font.weight: Font.DemiBold
            }

            Caption {
                visible: overviewPage.running && !Look.t.highContrast
                anchors.top: parent.top
                anchors.right: parent.right
                anchors.topMargin: 5
                anchors.rightMargin: 8
                text: "dBFS \u2191"
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                font.weight: Font.Medium
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }

            Caption {
                id: ribbonOutLabel
                objectName: "ribbonOutLabel"
                anchors.bottom: parent.bottom
                anchors.left: parent.left
                anchors.bottomMargin: 5
                anchors.leftMargin: 10
                text: "OUT · what others hear"
                color: Look.t.signal_out
                font.pixelSize: Look.fsCaption
                font.weight: Font.DemiBold
            }

            Item {
                id: ribbonBox
                implicitHeight: ribbonWell.waveHeight
                clip: true
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: ribbonInLabel.bottom
                anchors.bottom: ribbonOutLabel.top
                anchors.leftMargin: 8
                anchors.rightMargin: overviewPage.running && !Look.t.highContrast ? 46 : 8
                anchors.topMargin: 2
                anchors.bottomMargin: 2

                // Calibrated dual upward-rising dBFS grid matching LevelRibbon.paint (-60..0 dBFS per lane).
                Canvas {
                    visible: overviewPage.running && !Look.t.highContrast
                    anchors.fill: parent
                    Accessible.ignored: true
                    property color gridCol: Look.t.border_strong
                    onGridColChanged: requestPaint()
                    onWidthChanged: requestPaint()
                    onHeightChanged: requestPaint()
                    onPaint: {
                        const ctx = getContext("2d")
                        ctx.reset()
                        if (width <= 0 || height <= 0)
                            return
                        const gap = 14
                        const laneH = Math.max(4, (height - gap) / 2)
                        const lanes = [
                            { top: 0, bottom: laneH },
                            { top: laneH + gap, bottom: height },
                        ]
                        // Subtle -5 s vertical midpoint reference line
                        ctx.strokeStyle = Qt.rgba(gridCol.r, gridCol.g, gridCol.b, 0.35)
                        ctx.lineWidth = 1
                        ctx.setLineDash([3, 4])
                        ctx.beginPath()
                        const midX = Math.round(width * 0.5) + 0.5
                        ctx.moveTo(midX, 2)
                        ctx.lineTo(midX, height - 2)
                        ctx.stroke()
                        // Calibrated -12 dB (0.80) and -30 dB (0.50) upward gridlines in both lanes
                        ctx.strokeStyle = Qt.rgba(gridCol.r, gridCol.g, gridCol.b, 0.45)
                        for (const lane of lanes) {
                            const baseline = lane.bottom - 0.5
                            const reach = Math.max(1, (lane.bottom - lane.top) - 3)
                            for (const share of [0.80, 0.50]) {
                                const y = Math.round(baseline - reach * share) + 0.5
                                ctx.beginPath()
                                ctx.moveTo(0, y)
                                ctx.lineTo(width, y)
                                ctx.stroke()
                            }
                        }
                        // Solid -60 dB floor baselines for both lanes
                        ctx.setLineDash([])
                        ctx.strokeStyle = Qt.rgba(gridCol.r, gridCol.g, gridCol.b, 0.72)
                        for (const lane of lanes) {
                            const baseY = Math.round(lane.bottom - 0.5) + 0.5
                            ctx.beginPath()
                            ctx.moveTo(0, baseY)
                            ctx.lineTo(width, baseY)
                            ctx.stroke()
                        }
                    }
                }

                // One sample wider than the box, slid by that sample between readings.
                Item {
                    id: ribbonStrip
                    readonly property real step: ribbonBox.width / (overviewPage.m.ribbonPoints - 1)
                    readonly property var levels: overviewPage.ui.levels
                    width: ribbonBox.width + step
                    height: ribbonBox.height
                    Component.onCompleted: x = -step
                    onStepChanged: if (!scroll.running) x = -step
                    // Hidden with its page, it takes each reading without sliding.
                    // Skip restarting the animation when reduced motion is active or all samples are silent.
                    function hasSignal() {
                        for (let i = 0; i < levels.length; ++i) {
                            const p = levels[i]
                            if (p[0] > -59.5 || p[1] > -59.5)
                                return true
                        }
                        return false
                    }
                    onLevelsChanged: {
                        if (!visible)
                            return
                        if (Look.reducedMotion || !hasSignal()) {
                            scroll.stop()
                            x = -step
                            return
                        }
                        scroll.restart()
                    }
                    NumberAnimation on x {
                        id: scroll
                        objectName: "ribbonScroll"
                        running: false
                        from: 0
                        to: -ribbonStrip.step
                        duration: Look.movement(overviewPage.m.levelIntervalMs)
                    }
                    LevelRibbon {
                        objectName: "levelRibbon"
                        // Nothing is measured while the audio is stopped.
                        visible: overviewPage.running
                        width: ribbonStrip.width
                        height: ribbonStrip.height
                        points: ribbonStrip.levels
                        Accessible.role: Accessible.Graphic
                        Accessible.name: "Level, last 10 seconds"
                    }
                }
                // Stopped: the centre line and a note of when the trace begins.
                Rectangle {
                    visible: !overviewPage.running
                    width: parent.width
                    height: 1
                    anchors.verticalCenter: parent.verticalCenter
                    color: Look.t.data_grid
                }
                Rectangle {
                    objectName: "ribbonWaiting"
                    visible: !overviewPage.running
                    anchors.centerIn: parent
                    implicitWidth: waitingRow.implicitWidth + 32
                    implicitHeight: 34
                    radius: height / 2
                    color: Look.t.pill_surface
                    border.color: Look.t.pill_edge
                    Row {
                        id: waitingRow
                        anchors.centerIn: parent
                        spacing: 10
                        Rectangle {
                            width: 22
                            height: 22
                            radius: 11
                            color: Look.t.accent_fill
                            anchors.verticalCenter: parent.verticalCenter
                            LineIcon {
                                anchors.centerIn: parent
                                width: 10
                                height: 10
                                grid: 12
                                stroke: Look.t.accent_bright
                                path: "M3.5 2l6.5 4-6.5 4z"
                            }
                        }
                        StatusText {
                            text: "Starts when you press Start"
                            color: Look.t.text_primary
                            font.pixelSize: Look.fsCaption
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }

            // Dedicated right-hand dBFS scale gutter matching both upward-rising IN and OUT lanes.
            Item {
                id: ribbonScaleGutter
                visible: overviewPage.running && !Look.t.highContrast
                anchors.left: ribbonBox.right
                anchors.right: parent.right
                anchors.rightMargin: 8
                anchors.top: ribbonBox.top
                anchors.bottom: ribbonBox.bottom
                readonly property real laneGap: 14
                readonly property real laneH: Math.max(4, (height - laneGap) / 2)
                Accessible.ignored: true
                Rectangle {
                    x: 0
                    y: 2
                    width: 1
                    height: Math.max(0, parent.height - 4)
                    color: Look.t.data_grid
                    Accessible.ignored: true
                }
                Repeater {
                    model: [
                        { label: "0",   lane: 0, share: 1.0  },
                        { label: "-30", lane: 0, share: 0.50 },
                        { label: "-60", lane: 0, share: 0.0  },
                        { label: "0",   lane: 1, share: 1.0  },
                        { label: "-30", lane: 1, share: 0.50 },
                        { label: "-60", lane: 1, share: 0.0  },
                    ]
                    delegate: Item {
                        id: gutterTick
                        required property var modelData
                        readonly property real laneTop: modelData.lane === 0 ? 0 : ribbonScaleGutter.laneH + ribbonScaleGutter.laneGap
                        readonly property real laneBottom: modelData.lane === 0 ? ribbonScaleGutter.laneH : ribbonScaleGutter.height
                        readonly property real reach: Math.max(1, (laneBottom - laneTop) - 3)
                        readonly property real rawY: (laneBottom - 0.5) - reach * modelData.share
                        x: 0
                        y: Math.max(laneTop + 5, Math.min(laneBottom - 5, Math.round(rawY)))
                        width: ribbonScaleGutter.width
                        height: 1
                        visible: ribbonScaleGutter.laneH >= 32 || modelData.share !== 0.50
                        Accessible.ignored: true
                        Rectangle {
                            x: 0
                            y: 0
                            width: 4
                            height: 1
                            color: Look.t.border_strong
                        }
                        Text {
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            text: gutterTick.modelData.label
                            textFormat: Text.PlainText
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                            font.features: { "tnum": 1 }
                            Accessible.ignored: true
                        }
                    }
                }
            }
        }

        // True full-width horizontal time ruler aligned 1:1 with the 10-second oscilloscope plot.
        Item {
            objectName: "ribbonTimeAxis"
            visible: overviewPage.running && !Look.t.highContrast
            implicitHeight: 15
            Layout.fillWidth: true
            Layout.leftMargin: 8
            Layout.rightMargin: overviewPage.running && !Look.t.highContrast ? 46 : 8
            Accessible.ignored: true
            Text {
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                text: "-10 s"
                textFormat: Text.PlainText
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.verticalCenter: parent.verticalCenter
                text: "-5 s"
                textFormat: Text.PlainText
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }
            Text {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                text: "Now"
                textFormat: Text.PlainText
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }
        }
    }

    // Unified equalizer glance module: heading, layer summary and action over an obsidian plot well.
    Surface {
        objectName: "eqPreviewCard"
        pad: 12
        spacing: 4
        Layout.fillWidth: true

        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            Text {
                textFormat: Text.PlainText
                text: "Equalizer"
                color: Look.t.text_primary
                font.pixelSize: Look.fsLead + 1
                font.weight: Font.DemiBold
                Accessible.role: Accessible.Heading
                Accessible.name: text
            }
            Caption {
                text: overviewPage.m.eq.layers.text
                font.pixelSize: Look.fsCaption
                Layout.fillWidth: true
                elide: Text.ElideRight
            }
            // Quiet inline curve legend so Overview EQ curves are immediately identifiable.
            Row {
                visible: overviewPage.width >= 780 && !Look.t.highContrast
                spacing: 12
                Layout.alignment: Qt.AlignVCenter
                Accessible.ignored: true
                Row {
                    spacing: 5
                    Rectangle { width: 12; height: 2; radius: 1; color: Look.t.data_curve; anchors.verticalCenter: parent.verticalCenter }
                    Text { textFormat: Text.PlainText; text: "Total"; color: Look.t.text_muted; font.pixelSize: Look.fsCaption; anchors.verticalCenter: parent.verticalCenter }
                }
                Row {
                    spacing: 5
                    Row {
                        spacing: 2
                        anchors.verticalCenter: parent.verticalCenter
                        Repeater { model: 2; Rectangle { width: 5; height: 1.5; color: Look.t.data_text } }
                    }
                    Text { textFormat: Text.PlainText; text: "Auto-EQ"; color: Look.t.text_muted; font.pixelSize: Look.fsCaption; anchors.verticalCenter: parent.verticalCenter }
                }
                Row {
                    spacing: 5
                    Row {
                        spacing: 2
                        anchors.verticalCenter: parent.verticalCenter
                        Repeater { model: 3; Rectangle { width: 2; height: 2; radius: 1; color: Look.t.data_text_muted } }
                    }
                    Text { textFormat: Text.PlainText; text: "HP 80 Hz"; color: Look.t.text_muted; font.pixelSize: Look.fsCaption; anchors.verticalCenter: parent.verticalCenter }
                }
            }
            Btn {
                objectName: "openEqualizer"
                text: "Open equalizer"
                enabled: true
                onClicked: overviewPage.m.page.setIndex(overviewPage.m.equalizerPage)
            }
        }

        Rectangle {
            radius: Look.t.radiusControl
            color: Look.t.data_surface
            border.color: Look.t.border
            clip: true
            implicitHeight: eqPreview.implicitHeight + 6
            Layout.fillWidth: true

            EQGraphPreview {
                id: eqPreview
                objectName: "eqPreview"
                graph: overviewPage.m.eq.curve
                implicitHeight: (overviewPage.wide ? 112 : 102) + overviewPage.eqPreviewHeightBonus
                anchors.fill: parent
                anchors.leftMargin: 4
                anchors.rightMargin: 4
                anchors.topMargin: 3
                anchors.bottomMargin: 3
                Accessible.role: Accessible.Graphic
                Accessible.name: "Equalizer preview"
                Accessible.description: overviewPage.m.eq.curve ? overviewPage.m.eq.curve.accessibleDescription : ""
            }
        }
    }

    // Grounded studio control deck: headphone monitoring above a hairline, guided setup & tools below.
    Surface {
        id: overviewControlDeck
        objectName: "overviewControlDeck"
        pad: 12
        spacing: 6
        Layout.fillWidth: true

        ColumnLayout {
            spacing: 4
            Layout.fillWidth: true
            RowLayout {
                objectName: "monitorCard"
                spacing: 10
                Layout.fillWidth: true
                Btn {
                    id: listenButton
                    objectName: "listenToMyselfButton"
                    proxy: overviewPage.m.monitor.toggle
                    look: overviewPage.m.monitor.toggle.checked ? "primary" : "plain"
                    // Mirror the model's check state on AbstractButton so assistive tech hears toggle state.
                    checkable: true
                    checked: overviewPage.m.monitor.toggle.checked
                    onCheckedChanged: if (checked !== overviewPage.m.monitor.toggle.checked) {
                        checked = Qt.binding(() => overviewPage.m.monitor.toggle.checked)
                    }
                    // A button that stays pressed toggles, so assistive technology can switch it as a toggle too.
                    Accessible.onToggleAction: click()
                }
                // Explicit operating-state badge so monitoring mode is unambiguous at a glance.
                Rectangle {
                    id: monitorStateBadge
                    objectName: "monitorStateBadge"
                    readonly property bool live: overviewPage.m.monitor.toggle.checked
                    implicitWidth: monitorStateRow.implicitWidth + 14
                    implicitHeight: 22
                    radius: height / 2
                    color: live ? Look.t.status_ok_surface : Look.t.data_surface
                    border.width: 1
                    border.color: live ? Look.t.status_ok_border : Look.t.panel_edge
                    Accessible.ignored: true
                    Row {
                        id: monitorStateRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6
                            height: 6
                            radius: 3
                            anchors.verticalCenter: parent.verticalCenter
                            color: monitorStateBadge.live ? Look.t.status_ok_dot : Look.t.text_dim
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: monitorStateBadge.live ? "Live" : "Off"
                            color: monitorStateBadge.live ? Look.t.status_ok_text : Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                            font.weight: Font.DemiBold
                        }
                    }
                }
                Picker {
                    objectName: "monitorDevicePicker"
                    m: overviewPage.m
                    proxy: overviewPage.m.monitor.device
                    glyph: Look.hasIcons ? overviewPage.m.glyphs.speaker : ""
                    opacity: !overviewPage.m.monitor.toggle.enabled ? 0.55
                           : overviewPage.m.monitor.toggle.checked ? 1.0 : 0.78
                    Layout.fillWidth: true
                    Layout.minimumWidth: 110
                }
                Caption {
                    text: "Vol"
                    color: overviewPage.m.monitor.toggle.checked ? Look.t.text_primary : Look.t.text_muted
                    font.pixelSize: Look.fsBody
                    Layout.leftMargin: 6
                }
                Fader {
                    objectName: "monitorVolumeFader"
                    proxy: overviewPage.m.monitor.volume
                    muted: !overviewPage.m.monitor.toggle.checked
                    // A drag lands on whole percents. The handle travels the width less its own
                    // 16 and the slider's padding, so the minimum keeps a pixel per percent.
                    snap: 1
                    Layout.fillWidth: true
                    Layout.preferredWidth: 180
                    Layout.minimumWidth: 100 + 16 + leftPadding + rightPadding
                    Layout.maximumWidth: 260
                }
                Caption {
                    objectName: "monitorVolumeValue"
                    text: Math.round(overviewPage.m.monitor.volume.value) + "%"
                    color: overviewPage.m.monitor.toggle.checked ? Look.t.text_primary : Look.t.text_muted
                    font.pixelSize: Look.fsBody
                    font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                    horizontalAlignment: Text.AlignRight
                    Layout.preferredWidth: 42
                }
            }
            StatusText {
                objectName: "monitorStatusText"
                visible: text !== ""
                text: overviewPage.m.monitor.status.text
                color: overviewPage.m.monitor.status.state === "warn" ? Look.t.status_warn_text : Look.t.text_muted
                font.pixelSize: Look.fsBody
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }

        Rectangle {
            implicitHeight: 1
            color: Look.t.panel_edge
            Layout.fillWidth: true
            Layout.topMargin: 1
            Layout.bottomMargin: 1
        }

        ColumnLayout {
            spacing: 4
            Layout.fillWidth: true
            Flow {
                id: quickActionsFlow
                spacing: 10
                Layout.fillWidth: true
                Btn {
                    id: voiceSetupButton
                    objectName: "voiceSetupButton"
                    proxy: overviewPage.m.presets.voiceSetup
                    look: overviewPage.ov.recommendSetup ? "soft" : "plain"
                }
                Rectangle {
                    id: setupDivider
                    visible: overviewPage.wide
                    width: 1
                    height: 20
                    y: Math.round((voiceSetupButton.height - height) / 2)
                    color: Look.t.border_strong
                    Accessible.ignored: true
                }
                Text {
                    visible: overviewPage.wide
                    height: voiceSetupButton.height
                    verticalAlignment: Text.AlignVCenter
                    textFormat: Text.PlainText
                    text: "Tools"
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    font.weight: Font.DemiBold
                    Accessible.ignored: true
                }
                Btn {
                    id: testSoundButton
                    proxy: overviewPage.m.presets.testSound
                }
                Btn {
                    id: autoEqButton
                    proxy: overviewPage.m.presets.autoEq
                }
            }
            StatusText {
                objectName: "setupLine"
                text: overviewPage.ov.setupLine
                color: Look.t.text_muted
                font.pixelSize: Look.fsBody
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }
    }

    // The window's shortcuts, read from its own actions; a narrow pane wraps them.
    Flow {
        id: shortcutRow
        objectName: "shortcutRow"
        spacing: 20
        opacity: Look.t.highContrast ? 1.0 : 0.94
        Layout.fillWidth: true
        Layout.leftMargin: 2
        Layout.topMargin: -4
        Repeater {
            model: overviewPage.m.shortcuts
            delegate: Row {
                id: shortcut
                required property var modelData
                readonly property bool inactiveNow: (modelData.action === "Start" && overviewPage.running)
                    || (modelData.action === "Stop" && !overviewPage.running)
                opacity: inactiveNow && !Look.t.highContrast ? 0.72 : 1.0
                spacing: 6
                Accessible.role: Accessible.StaticText
                Accessible.name: modelData.keys.join("+") + ": " + modelData.action
                Repeater {
                    model: shortcut.modelData.keys
                    delegate: Rectangle {
                        id: keycap
                        required property string modelData
                        implicitWidth: Math.max(22, keyLabel.implicitWidth + 12)
                        implicitHeight: 22
                        radius: 7
                        border.color: Look.t.key_edge
                        gradient: Gradient {
                            GradientStop { position: 0; color: Look.t.key_top }
                            GradientStop { position: 1; color: Look.t.key_bottom }
                        }
                        Accessible.ignored: true
                        Text {
                            id: keyLabel
                            anchors.centerIn: parent
                            textFormat: Text.PlainText
                            text: keycap.modelData
                            color: Look.t.key_text
                            font.pixelSize: Look.fsCaption
                            font.weight: Font.DemiBold
                        }
                    }
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    leftPadding: 2
                    textFormat: Text.PlainText
                    text: shortcut.modelData.action
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    Accessible.ignored: true
                }
            }
        }
    }
}
