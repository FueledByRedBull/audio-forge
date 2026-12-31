// Health page: what the stream is doing, in words, with the engine's counters behind a section.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

Page {
    id: healthPage
    objectName: "healthPage"
    spacing: 12
    // The shared model, and the bridge for the diagnostics export and the drop counter.
    required property var m
    required property QuickBridge ui
    readonly property var v130: healthPage.m.v130 ?? null
    readonly property bool heroWide: width >= 960
    readonly property bool twoCol: width >= 980
    readonly property string heroHealthState: Look.statusState(healthPage.m.status.health)
    readonly property string routeDisplayText: {
        const raw = healthPage.m.health && healthPage.m.health.route ? healthPage.m.health.route.text : ""
        return raw.replace(/ -> /g, " \u2192 ")
    }
    readonly property string processingModeText: {
        const mode = healthPage.m.top && healthPage.m.top.mode ? healthPage.m.top.mode : null
        if (!mode)
            return "—"
        if (mode.items && mode.index >= 0 && mode.index < mode.items.length)
            return mode.items[mode.index]
        return mode.text && mode.text !== "" ? mode.text : "—"
    }
    readonly property int enabledStageCount: {
        const chain = healthPage.m.sidebar && healthPage.m.sidebar.chain ? healthPage.m.sidebar.chain : []
        let count = 0
        for (let i = 0; i < chain.length; ++i) {
            const toggle = chain[i].toggle
            if (!toggle || toggle.checked)
                count += 1
        }
        return count
    }
    readonly property int totalStageCount: {
        const chain = healthPage.m.sidebar && healthPage.m.sidebar.chain ? healthPage.m.sidebar.chain : []
        return chain.length
    }
    readonly property bool routeLatencyMeasured: !!(healthPage.m.top && healthPage.m.top.latency
        && healthPage.m.top.latency.data && healthPage.m.top.latency.data.measured)
    readonly property string routeLatencyText: {
        const raw = healthPage.m.top && healthPage.m.top.latency ? healthPage.m.top.latency.text : ""
        return healthPage.routeLatencyMeasured && raw && raw !== "--" ? raw : "Not measured"
    }
    function dotColor(state: string): color {
        if (state === "ok")
            return Look.t.status_ok_dot
        if (state === "warn")
            return Look.t.status_warn_text
        if (state === "bad")
            return Look.t.status_bad_text
        return Look.t.text_dim
    }
    function streamEntry(title: string): var {
        const rows = healthPage.m.health && healthPage.m.health.stream ? healthPage.m.health.stream : []
        for (let i = 0; i < rows.length; ++i) {
            if (rows[i] && rows[i].title === title)
                return rows[i]
        }
        return null
    }
    function streamValue(title: string): string {
        const entry = streamEntry(title)
        if (!entry || !entry.proxy || entry.proxy.text === undefined)
            return "—"
        const txt = String(entry.proxy.text)
        const val = txt.startsWith(title + ":") ? txt.slice(title.length + 1).trim() : txt
        return val !== "" ? val.charAt(0).toUpperCase() + val.slice(1) : "—"
    }
    function streamState(title: string): string {
        const entry = streamEntry(title)
        return entry && entry.proxy ? Look.statusState(entry.proxy) : "idle"
    }

    // Recessed telemetry KPI tile inside the top status hero card (sized tightly to content like OverviewPage).
    component KpiTile: Rectangle {
        id: tile
        property string label: ""
        property string accessibleLabel: ""
        property string value: ""
        property color valueColor: Look.t.text_primary
        property string dotState: ""
        implicitWidth: Math.max(96, Math.max(tileLabelText.implicitWidth,
                                             (tile.dotState !== "" ? 10 : 0) + tileValueText.implicitWidth) + 24)
        implicitHeight: Math.max(42, tileCol.implicitHeight + 10)
        radius: Look.t.radiusControl
        color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.78)
        border.width: Look.t.highContrast ? 1 : 0
        border.color: Look.t.control_edge
        Accessible.role: Accessible.StaticText
        Accessible.name: (tile.accessibleLabel !== "" ? tile.accessibleLabel : tile.label) + ": " + tile.value
        Column {
            id: tileCol
            anchors.centerIn: parent
            spacing: 2
            Text {
                id: tileLabelText
                textFormat: Text.PlainText
                text: tile.label
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                elide: Text.ElideRight
                width: Math.min(implicitWidth, Math.max(0, tile.width - 12))
                Accessible.ignored: true
            }
            Row {
                spacing: 4
                Rectangle {
                    visible: tile.dotState !== ""
                    width: 6
                    height: 6
                    radius: 3
                    anchors.verticalCenter: parent.verticalCenter
                    color: tile.dotState !== "" ? healthPage.dotColor(tile.dotState) : "transparent"
                    Accessible.ignored: true
                }
                Text {
                    id: tileValueText
                    textFormat: Text.PlainText
                    text: tile.value
                    color: tile.valueColor
                    font.pixelSize: Look.fsBody
                    font.weight: Font.DemiBold
                    font.features: { "tnum": 1 }
                    elide: Text.ElideRight
                    width: Math.min(implicitWidth, Math.max(0, tile.width - 12 - (tile.dotState !== "" ? 10 : 0)))
                    Accessible.ignored: true
                }
            }
        }
    }

    // Summary key-value cell for the bottom Route & audio engine card.
    component EngineCell: ColumnLayout {
        id: cell
        property string label: ""
        property string value: ""
        spacing: 2
        Layout.fillWidth: true
        Accessible.role: Accessible.StaticText
        Accessible.name: cell.label + ": " + cell.value
        Caption {
            text: cell.label
            font.pixelSize: Look.fsCaption
            Layout.fillWidth: true
            Accessible.ignored: true
        }
        Text {
            textFormat: Text.PlainText
            text: cell.value
            color: Look.t.text_primary
            font.pixelSize: Look.fsBody
            font.weight: Font.Medium
            font.features: { "tnum": 1 }
            elide: Text.ElideRight
            Layout.fillWidth: true
            Accessible.ignored: true
        }
    }

    ColumnLayout {
        spacing: 2
        Layout.topMargin: 0
        Layout.leftMargin: 2
        Layout.fillWidth: true
        Heading {
            objectName: "healthTitle"
            text: "Health"
            Accessible.role: Accessible.Heading
            Accessible.name: text
        }
        Caption {
            text: "Live stream telemetry, route verification, and runtime protection status."
            font.pixelSize: Look.fsBody
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
    }

    Surface {
        id: heroCard
        pad: 12
        Layout.fillWidth: true
        // Unified ambient radial glow matching OverviewPage's hero banner treatment.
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
                bad: Look.t.status_bad_text
            })[healthPage.heroHealthState] ?? Look.t.pane_glow
            Behavior on glowColor { ColorAnimation { duration: Look.t.motionStatus } }
            Component.onCompleted: {
                if (heroGrid.parent)
                    heroGrid.parent.z = 1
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
        GridLayout {
            id: heroGrid
            columns: healthPage.heroWide ? 2 : 1
            columnSpacing: 16
            rowSpacing: 10
            Layout.fillWidth: true

            RowLayout {
                spacing: 12
                Layout.fillWidth: true
                Layout.minimumWidth: healthPage.heroWide ? 280 : 0
                Layout.alignment: Qt.AlignVCenter
                Item {
                    implicitWidth: 20
                    implicitHeight: 20
                    Layout.alignment: Qt.AlignVCenter
                    Accessible.ignored: true
                    Rectangle {
                        visible: healthPage.heroHealthState !== "idle"
                        anchors.fill: parent
                        radius: width / 2
                        color: Qt.rgba(heroStatusDot.color.r, heroStatusDot.color.g, heroStatusDot.color.b, 0.14)
                    }
                    Rectangle {
                        id: heroStatusDot
                        anchors.centerIn: parent
                        width: healthPage.heroHealthState === "idle" ? 14 : 10
                        height: width
                        radius: width / 2
                        color: healthPage.heroHealthState === "idle" ? "transparent" : healthPage.dotColor(healthPage.heroHealthState)
                        border.width: healthPage.heroHealthState === "idle" ? 2 : 0
                        border.color: healthPage.heroHealthState === "idle" ? Look.t.control_edge : "transparent"
                        Behavior on color { ColorAnimation { duration: Look.t.motionStatus } }
                    }
                }
                ColumnLayout {
                    id: heroTextCol
                    spacing: 2
                    Layout.fillWidth: true
                    Heading {
                        text: healthPage.m.health.advice.text
                        font.pixelSize: Look.fsHeading
                        font.weight: Font.Normal
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                        Accessible.name: healthPage.m.health.advice.name + ": " + text
                    }
                    Caption {
                        text: healthPage.routeDisplayText
                        font.pixelSize: Look.fsBody
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
            }

            RowLayout {
                spacing: 8
                Layout.fillWidth: !healthPage.heroWide
                Layout.alignment: healthPage.heroWide ? Qt.AlignRight | Qt.AlignVCenter : Qt.AlignLeft
                KpiTile {
                    objectName: "healthKpiTransport"
                    label: "Transport"
                    accessibleLabel: "Audio transport"
                    dotState: !healthPage.v130 ? ""
                            : healthPage.v130.apoFaultCount > 0 ? "bad"
                            : healthPage.v130.processingTransport === "direct_apo" && healthPage.v130.apoAlive ? "ok"
                            : healthPage.v130.processingTransport === "direct_apo" ? "warn"
                            : healthPage.heroHealthState === "bad" ? "bad"
                            : healthPage.heroHealthState === "warn" ? "warn"
                            : healthPage.heroHealthState === "ok" ? "ok"
                            : "idle"
                    value: healthPage.v130 && healthPage.v130.processingTransport === "direct_apo"
                           ? "Direct APO" : "Virtual cable"
                    valueColor: healthPage.v130 && healthPage.v130.apoFaultCount > 0
                                ? Look.t.status_bad_text : Look.t.text_primary
                    Layout.fillWidth: !healthPage.heroWide
                }
                KpiTile {
                    objectName: "healthKpiProtection"
                    label: "Auto-recovery"
                    dotState: !healthPage.v130 ? "idle"
                            : healthPage.v130.breakerTripped ? "bad"
                            : healthPage.v130.breakerSummary !== "Healthy" ? "warn"
                            : "ok"
                    value: !healthPage.v130 ? "—"
                         : healthPage.v130.breakerTripped ? "Tripped"
                         : healthPage.v130.breakerSummary !== "Healthy" ? healthPage.v130.breakerSummary
                         : "Ready"
                    valueColor: !healthPage.v130 ? Look.t.text_muted
                              : healthPage.v130.breakerTripped ? Look.t.status_bad_text
                              : healthPage.v130.breakerSummary !== "Healthy" ? Look.t.status_warn_text
                              : Look.t.status_ok_text
                    Layout.fillWidth: !healthPage.heroWide
                }
            }
        }
    }

    // Quiet 1px horizontal scan guide between telemetry rows inside a card.
    component RowHairline: Rectangle {
        implicitHeight: 1
        color: Look.t.highContrast ? Look.t.border : Qt.alpha(Look.t.panel_edge, 0.22)
        Layout.fillWidth: true
        Layout.leftMargin: 6
        Layout.rightMargin: 6
    }

    // Concise label/value row for runtime protection telemetry, pixel-aligned with HealthRow.
    component V130HealthRow: RowLayout {
        id: hRow
        property string label: ""
        property string value: ""
        property string dotState: "idle"
        property color valueColor: Look.t.text_primary
        spacing: 10
        Layout.fillWidth: true
        Layout.topMargin: 6
        Layout.bottomMargin: 6
        Accessible.role: Accessible.StaticText
        Accessible.name: hRow.label + ": " + hRow.value
        Rectangle {
            objectName: "v130HealthDot"
            implicitWidth: 8
            implicitHeight: 8
            radius: 4
            color: hRow.dotState === "idle" ? Look.t.border_strong : healthPage.dotColor(hRow.dotState)
            opacity: hRow.dotState === "idle" && !Look.t.highContrast ? 0.55 : 1.0
            Accessible.ignored: true
        }
        Caption {
            text: hRow.label
            color: Look.t.text_primary
            font.pixelSize: Look.fsBody + 1
            font.weight: Font.Medium
            Layout.preferredWidth: 156
            wrapMode: Text.Wrap
            Accessible.ignored: true
        }
        Text {
            textFormat: Text.PlainText
            text: hRow.value
            color: hRow.value === "Off" || hRow.value === "Not installed" ? Look.t.text_muted : hRow.valueColor
            font.pixelSize: Look.fsBody + 1
            font.weight: hRow.value === "Off" || hRow.value === "Not installed" ? Font.Normal : Font.Medium
            font.features: { "tnum": 1 }
            horizontalAlignment: Text.AlignRight
            wrapMode: Text.Wrap
            Layout.fillWidth: true
            Accessible.ignored: true
        }
    }

    GridLayout {
        columns: healthPage.twoCol ? 2 : 1
        columnSpacing: 16
        rowSpacing: 14
        Layout.fillWidth: true

        // Left column: unified Audio stream card combining Signal and Stream telemetry.
        ColumnLayout {
            spacing: 14
            Layout.fillWidth: true
            Layout.fillHeight: healthPage.twoCol
            Layout.preferredWidth: healthPage.twoCol ? 1 : -1
            Layout.alignment: Qt.AlignTop

            Surface {
                id: audioStreamCard
                objectName: "healthAudioStreamCard"
                pad: 16
                spacing: 4
                Layout.fillWidth: true
                Layout.fillHeight: healthPage.twoCol
                Title { text: "Audio stream"; bottomPadding: 6 }
                // Decision-critical metrics promoted as interactive HealthRow tiles (zero duplication below).
                RowLayout {
                    objectName: "healthStreamSummary"
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.bottomMargin: 8
                    Repeater {
                        model: {
                            const rows = healthPage.m.health && healthPage.m.health.stream ? healthPage.m.health.stream : []
                            const promoted = ["Latency", "Dropouts", "Drops"]
                            return promoted
                                .map(title => rows.find(r => r && r.title === title))
                                .filter(r => !!r)
                        }
                        delegate: HealthRow {
                            required property var modelData
                            row: modelData
                            tile: true
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                        }
                    }
                }
                Title {
                    text: "Signal"
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    Layout.topMargin: 2
                }
                Repeater {
                    model: healthPage.m.health.signal
                    delegate: ColumnLayout {
                        id: sigItem
                        required property var modelData
                        required property int index
                        spacing: 0
                        Layout.fillWidth: true
                        RowHairline { visible: sigItem.index > 0 }
                        HealthRow {
                            row: sigItem.modelData
                            Layout.fillWidth: true
                        }
                    }
                }
                Rectangle {
                    implicitHeight: 1
                    color: Look.t.highContrast ? Look.t.border : Qt.alpha(Look.t.panel_edge, 0.42)
                    Layout.fillWidth: true
                    Layout.leftMargin: 6
                    Layout.rightMargin: 6
                    Layout.topMargin: 8
                    Layout.bottomMargin: 6
                }
                Title {
                    text: "Stream"
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                }
                // Remaining stream detail rows (Latency, Dropouts, Drops are promoted cleanly above).
                Repeater {
                    model: {
                        const rows = healthPage.m.health && healthPage.m.health.stream ? healthPage.m.health.stream : []
                        const promoted = { "Latency": true, "Dropouts": true, "Drops": true }
                        return rows.filter(r => r && !promoted[r.title])
                    }
                    delegate: ColumnLayout {
                        id: stmItem
                        required property var modelData
                        required property int index
                        spacing: 0
                        Layout.fillWidth: true
                        RowHairline { visible: stmItem.index > 0 }
                        HealthRow {
                            row: stmItem.modelData
                            Layout.fillWidth: true
                        }
                    }
                }
                Item {
                    visible: healthPage.twoCol
                    Layout.fillHeight: true
                    Accessible.ignored: true
                }
            }
        }

        // Right column: Runtime protection telemetry paired with Route & calibration.
        ColumnLayout {
            spacing: 14
            Layout.fillWidth: true
            Layout.fillHeight: healthPage.twoCol
            Layout.preferredWidth: healthPage.twoCol ? 1 : -1
            Layout.alignment: Qt.AlignTop

            Surface {
                id: v130Card
                objectName: "healthV130Card"
                readonly property var v: healthPage.v130
                visible: !!v
                pad: 16
                spacing: 2
                Layout.fillWidth: true
                Title { text: "Protection & runtime"; bottomPadding: 6 }
                V130HealthRow {
                    objectName: "healthTransportRow"
                    label: "APO runtime"
                    dotState: !v130Card.v ? "idle"
                            : v130Card.v.apoFaultCount > 0 ? "bad"
                            : v130Card.v.apoInstalled && v130Card.v.apoAlive ? "ok"
                            : v130Card.v.processingTransport === "direct_apo" ? "warn"
                            : "idle"
                    value: !v130Card.v ? ""
                         : !v130Card.v.apoInstalled && v130Card.v.processingTransport !== "direct_apo"
                           ? "Not installed"
                           : v130Card.v.apoStatusLabel
                             + (v130Card.v.apoSlotLabel && v130Card.v.apoSlotLabel !== "None"
                                ? " · Slot " + v130Card.v.apoSlotLabel : "")
                             + " · " + v130Card.v.apoFaultCount
                             + (v130Card.v.apoFaultCount === 1 ? " fault" : " faults")
                    valueColor: v130Card.v && v130Card.v.apoFaultCount > 0
                                ? Look.t.status_bad_text : Look.t.text_primary
                }
                RowHairline {}
                V130HealthRow {
                    objectName: "healthAecRow"
                    label: "Echo cancellation"
                    dotState: !v130Card.v || !v130Card.v.aecEnabled ? "idle"
                            : v130Card.v.aecActive && v130Card.v.aecAuxUnderruns === 0 ? "ok"
                            : "warn"
                    value: !v130Card.v ? ""
                         : !v130Card.v.aecEnabled ? "Off"
                         : v130Card.v.aecEvidenceText.replace(/\.$/, "")
                }
                RowHairline {}
                V130HealthRow {
                    objectName: "healthDfRow"
                    label: "DeepFilter runtime"
                    dotState: !v130Card.v ? "idle"
                            : v130Card.v.dfAdaptiveStepdowns > 0 ? "warn"
                            : v130Card.v.dfVoiceHoldEnabled || v130Card.v.dfAdaptiveLadderEnabled ? "ok"
                            : "idle"
                    value: !v130Card.v ? ""
                         : (!v130Card.v.dfVoiceHoldEnabled && !v130Card.v.dfAdaptiveLadderEnabled)
                           ? "Off"
                           : v130Card.v.dfEvidenceText.replace(/\.$/, "")
                }
                RowHairline {}
                V130HealthRow {
                    objectName: "healthVgRow"
                    label: "Voice protection"
                    dotState: !v130Card.v ? "idle"
                            : (v130Card.v.vgClickDuckingEnabled
                               || v130Card.v.vgPopGuardEnabled
                               || v130Card.v.vgSpeechProtectionEnabled) ? "ok"
                            : "idle"
                    value: !v130Card.v ? ""
                         : (!v130Card.v.vgClickDuckingEnabled
                            && !v130Card.v.vgPopGuardEnabled
                            && !v130Card.v.vgSpeechProtectionEnabled)
                           ? "Off"
                           : v130Card.v.vgEvidenceText.replace(/\.$/, "")
                }
                RowHairline {}
                V130HealthRow {
                    objectName: "healthMicLockRow"
                    label: "Mic lock & apps"
                    dotState: !v130Card.v ? "idle"
                            : v130Card.v.micVolumeLockEnabled && !v130Card.v.micVolumeLockActive ? "warn"
                            : v130Card.v.micVolumeLockEnabled && v130Card.v.micVolumeLockActive ? "ok"
                            : v130Card.v.usedByText !== "" ? "ok"
                            : "idle"
                    value: !v130Card.v ? ""
                         : (v130Card.v.micVolumeLockEnabled
                            ? (v130Card.v.micVolumeLockActive
                               ? "Locked at " + Math.round(v130Card.v.micVolumeLockPercent) + "% ("
                                 + v130Card.v.micVolumeLockRestores
                                 + (v130Card.v.micVolumeLockRestores === 1 ? " restore)" : " restores)")
                               : "Mic lock failed: "
                                 + (v130Card.v.micVolumeLockError !== ""
                                    ? v130Card.v.micVolumeLockError : "inactive"))
                            : "Mic lock off")
                           + (v130Card.v.usedByText !== "" ? " · " + v130Card.v.usedByText : "")
                    valueColor: v130Card.v && v130Card.v.micVolumeLockEnabled && !v130Card.v.micVolumeLockActive
                                ? Look.t.status_warn_text : Look.t.text_primary
                }
                RowHairline {}
                RowLayout {
                    spacing: 10
                    Layout.fillWidth: true
                    V130HealthRow {
                        objectName: "healthBreakerRow"
                        label: "Fault history"
                        dotState: !v130Card.v ? "idle"
                                : v130Card.v.breakerTripped ? "bad"
                                : v130Card.v.breakerSummary !== "Healthy" ? "warn"
                                : "ok"
                        value: !v130Card.v ? ""
                             : v130Card.v.breakerTripped
                               ? v130Card.v.breakerSummary
                               : (v130Card.v.apoFaultCount === 0 && v130Card.v.breakerSummary === "Healthy"
                                  ? "No recent restarts · 0 faults"
                                  : v130Card.v.breakerSummary + " · " + v130Card.v.apoFaultCount
                                    + (v130Card.v.apoFaultCount === 1 ? " fault" : " faults"))
                        valueColor: v130Card.v && v130Card.v.breakerTripped
                                    ? Look.t.status_bad_text : Look.t.text_primary
                    }
                    PushButton {
                        objectName: "healthResetBreakerBtn"
                        visible: !!v130Card.v && v130Card.v.breakerTripped
                        text: "Reset breaker"
                        Accessible.name: "Reset restart circuit breaker"
                        onClicked: if (v130Card.v) v130Card.v.resetRestartBreaker()
                    }
                }
            }

            Surface {
                id: engineSummaryCard
                objectName: "healthRouteSummaryCard"
                readonly property bool calibrated: healthPage.routeLatencyText !== "Not measured"
                pad: 16
                spacing: 12
                Layout.fillWidth: true
                Layout.fillHeight: healthPage.twoCol
                Title { text: "Route & calibration" }
                // Calibration-exclusive summary tiles (zero duplication with Audio stream rows).
                RowLayout {
                    spacing: 10
                    Layout.fillWidth: true
                    Rectangle {
                        implicitHeight: Math.max(66, calDelayCol.implicitHeight + 18)
                        radius: Look.t.radiusControl
                        color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.72)
                        border.width: 1
                        border.color: Look.t.highContrast ? Look.t.control_edge
                                    : engineSummaryCard.calibrated ? Look.t.status_ok_border
                                    : Qt.alpha(Look.t.status_warn_border, 0.42)
                        clip: true
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 1
                        Accessible.role: Accessible.StaticText
                        Accessible.name: "Measured route delay: " + healthPage.routeLatencyText
                        ColumnLayout {
                            id: calDelayCol
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 3
                            Caption {
                                text: "Measured route delay"
                                font.pixelSize: Look.fsCaption
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                                Accessible.ignored: true
                            }
                            RowLayout {
                                spacing: 6
                                Layout.fillWidth: true
                                Rectangle {
                                    width: 7
                                    height: 7
                                    radius: 3.5
                                    color: engineSummaryCard.calibrated ? Look.t.status_ok_dot : Look.t.status_warn_text
                                    Accessible.ignored: true
                                }
                                Text {
                                    textFormat: Text.PlainText
                                    text: healthPage.routeLatencyText
                                    color: engineSummaryCard.calibrated ? Look.t.status_ok_text : Look.t.status_warn_text
                                    font.pixelSize: Look.fsLead
                                    font.weight: Font.DemiBold
                                    font.features: { "tnum": 1 }
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                    Accessible.ignored: true
                                }
                            }
                            Caption {
                                text: engineSummaryCard.calibrated
                                      ? "Saved for the current audio route"
                                      : "Run loopback check to measure full delay"
                                font.pixelSize: Look.fsBody
                                wrapMode: Text.Wrap
                                Layout.fillWidth: true
                                Accessible.ignored: true
                            }
                        }
                    }
                    Rectangle {
                        implicitHeight: Math.max(66, calBasisCol.implicitHeight + 18)
                        radius: Look.t.radiusControl
                        color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.72)
                        border.width: 1
                        border.color: Look.t.highContrast ? Look.t.control_edge : Look.t.panel_edge
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 1
                        Accessible.role: Accessible.StaticText
                        Accessible.name: "Calibration status: "
                            + (engineSummaryCard.calibrated ? "Route calibrated" : "Uncalibrated, DSP estimate only")
                        ColumnLayout {
                            id: calBasisCol
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 3
                            Caption {
                                text: "Latency basis"
                                font.pixelSize: Look.fsCaption
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                                Accessible.ignored: true
                            }
                            Text {
                                textFormat: Text.PlainText
                                text: engineSummaryCard.calibrated ? "Measured total" : "DSP estimate only"
                                color: Look.t.text_primary
                                font.pixelSize: Look.fsLead
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                                Accessible.ignored: true
                            }
                            Caption {
                                text: engineSummaryCard.calibrated
                                      ? "Includes measured driver & route offset"
                                      : "Driver & cable delay not yet measured"
                                font.pixelSize: Look.fsBody
                                wrapMode: Text.Wrap
                                Layout.fillWidth: true
                                Accessible.ignored: true
                            }
                        }
                    }
                }
                GridLayout {
                    columns: 2
                    columnSpacing: 16
                    rowSpacing: 10
                    Layout.fillWidth: true
                    EngineCell {
                        label: "Processing mode"
                        value: healthPage.processingModeText
                    }
                    EngineCell {
                        label: "Signal chain"
                        value: healthPage.enabledStageCount + " / " + healthPage.totalStageCount + " active"
                    }
                }
                Item {
                    visible: healthPage.twoCol
                    Layout.fillHeight: true
                    Accessible.ignored: true
                }
                Flow {
                    spacing: 8
                    Layout.fillWidth: true
                    Btn {
                        proxy: healthPage.m.sidebar ? healthPage.m.sidebar.measureLatency : null
                        visible: !!proxy
                        look: !engineSummaryCard.calibrated ? "soft" : "plain"
                    }
                    PushButton {
                        text: "Transport settings"
                        Accessible.name: "Open transport settings"
                        onClicked: healthPage.m.page.setIndex(healthPage.m.settingsPage)
                    }
                }
            }
        }
    }

    // Standalone full-width technical diagnostics disclosure at the base of the page.
    // Kept in an always-visible ColumnLayout so its position is laid out before expansion.
    ColumnLayout {
        spacing: 8
        Layout.fillWidth: true
        Disclosure {
            id: details
            m: healthPage.m
            text: "Technical details"
            subject: "health"
            Layout.fillWidth: true
            Caption {
                parent: details
                anchors.right: details.right
                anchors.rightMargin: 76
                anchors.verticalCenter: details.verticalCenter
                visible: !details.open && details.width >= 440
                text: "Stream diagnostics, event trace & drop counter"
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                elide: Text.ElideRight
                z: 1
                Accessible.ignored: true
            }
        }
        Surface {
            visible: details.open
            spacing: 10
            Layout.fillWidth: true
            onVisibleChanged: if (visible) fadeIn.restart()
            FadeIn on opacity { id: fadeIn }
            Caption {
                text: "Point at or Tab to Drops or Recovery for the engine's raw counters, which a support report can include."
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            Caption {
                objectName: "healthEventTraceSummary"
                visible: !!healthPage.v130
                text: healthPage.v130 ? healthPage.v130.eventTraceSummary : ""
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                wrapMode: Text.Wrap
                Accessible.role: Accessible.StaticText
                Accessible.name: "Recent stream events: " + text
                Layout.fillWidth: true
            }
            Flow {
                spacing: 10
                Layout.fillWidth: true
                Btn {
                    text: "Export diagnostics"
                    help: "Save a support snapshot without audio or device names (Ctrl+Shift+D)"
                    enabled: true
                    onClicked: healthPage.ui.exportDiagnostics()
                }
                Btn {
                    text: "Reset drop counter"
                    help: "Set the dropped-audio count back to zero."
                    enabled: true
                    onClicked: healthPage.ui.resetDrops()
                }
            }
        }
    }
}
