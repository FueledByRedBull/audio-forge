// Overview page: the state in words, what was checked, the level ribbon, the equalizer at a
// glance, the setup actions and the window's shortcuts.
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
    spacing: 14

    // The status sentence: the state in words, beside a mark whose shape and colour only
    // repeat them.
    ColumnLayout {
        spacing: 4
        Layout.fillWidth: true
        Layout.topMargin: 4
        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            Item {
                implicitWidth: 20
                implicitHeight: 20
                Layout.alignment: Qt.AlignTop
                Layout.topMargin: Math.max(0, (headline.font.pixelSize * 1.3 - 20) / 2)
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
            Layout.topMargin: 6
            Behavior on opacity {
                NumberAnimation { duration: Look.t.motionStatus; easing.type: Easing.OutCubic }
            }
            Rectangle {
                id: usedByChip
                objectName: "overviewUsedByChip"
                visible: v130Strip.hasUsedBy
                implicitWidth: usedByLabel.implicitWidth + 16
                implicitHeight: 24
                radius: height / 2
                color: Look.t.pill_surface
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
                visible: v130Strip.hasRoute
                implicitWidth: transportLabel.implicitWidth + 16
                implicitHeight: 24
                radius: height / 2
                color: Look.t.pill_surface
                border.color: Look.t.pill_edge
                Accessible.role: Accessible.StaticText
                Accessible.name: v130Strip.v ? v130Strip.v.activeRouteSummary : ""
                Text {
                    id: transportLabel
                    anchors.centerIn: parent
                    textFormat: Text.PlainText
                    text: v130Strip.v ? v130Strip.v.activeRouteSummary : ""
                    color: Look.t.text_primary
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
            Layout.rightMargin: 16
            Layout.topMargin: 10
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
            Layout.topMargin: 10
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
            Layout.topMargin: 10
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
        // The heading, and after its first separator the status ("All set").
        readonly property int cut: overviewPage.ov.checksTitle.indexOf(" · ")
        readonly property string heading: cut < 0 ? overviewPage.ov.checksTitle
                                                  : overviewPage.ov.checksTitle.slice(0, cut)
        readonly property string status: cut < 0 ? "" : overviewPage.ov.checksTitle.slice(cut + 3)
        visible: overviewPage.ov.checks.length > 0
        spacing: 10
        Layout.fillWidth: true
        RowLayout {
            spacing: 14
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
                    // The device a line names reads quieter than its label.
                    readonly property bool split: modelData.detail !== ""
                    implicitHeight: Math.max(40, checkLine.implicitHeight + 16)
                    Layout.fillWidth: true
                    Rectangle {
                        visible: check.index > 0
                        x: 18
                        width: parent.width - 36
                        height: 1
                        color: Look.t.panel_edge
                    }
                    CheckMark {
                        id: checkMark
                        kind: check.modelData.kind
                        x: 18
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    RowLayout {
                        id: checkLine
                        spacing: 6
                        anchors.left: checkMark.right
                        anchors.leftMargin: 12
                        anchors.right: parent.right
                        anchors.rightMargin: 18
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
                Layout.margins: 18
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

    // Ten seconds of level: the microphone above the line, what others hear below.
    ColumnLayout {
        spacing: 10
        Layout.fillWidth: true
        RowLayout {
            spacing: 16
            Layout.fillWidth: true
            Layout.leftMargin: 2
            StatusText {
                objectName: "ribbonCaption"
                text: overviewPage.ov.ribbonCaption
                color: Look.t.text_primary
                font.pixelSize: Look.fsBody
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            // Which colour is which, with the level while the audio runs; the card
            // spells the halves out.
            Repeater {
                model: [[Look.t.signal_in, "IN"], [Look.t.signal_out, "OUT"]]
                delegate: Row {
                    id: key
                    required property var modelData
                    required property int index
                    spacing: 6
                    Rectangle {
                        width: 8
                        height: 8
                        radius: 4
                        color: key.modelData[0]
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Caption {
                        text: key.modelData[1] + " " + (overviewPage.running ? overviewPage.m.meters[key.index].valueText
                                                                             : "—")
                        color: key.modelData[0]
                        font.pixelSize: Look.fsCaption
                        font.features: { "tnum": 1 }
                    }
                }
            }
        }
        Surface {
            objectName: "levelRibbonCard"
            pad: 12
            spacing: 0
            Layout.fillWidth: true
            Item {
                id: ribbonBox
                implicitHeight: overviewPage.wide ? 80 : 72
                clip: true
                Layout.fillWidth: true
                // One sample wider than the box, slid by that sample between readings.
                Item {
                    id: ribbonStrip
                    readonly property real step: ribbonBox.width / (overviewPage.m.ribbonPoints - 1)
                    readonly property var levels: overviewPage.ui.levels
                    width: ribbonBox.width + step
                    height: ribbonBox.height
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
                // Which half is which: the microphone above the line, what others hear below.
                Caption {
                    objectName: "ribbonInLabel"
                    text: "IN · your microphone"
                    color: Look.t.signal_in
                    font.pixelSize: Look.fsCaption
                }
                Caption {
                    objectName: "ribbonOutLabel"
                    anchors.bottom: parent.bottom
                    text: "OUT · what others hear"
                    color: Look.t.signal_out
                    font.pixelSize: Look.fsCaption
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
        }
    }

    // A look at the curve; the Equalizer page edits it.
    ColumnLayout {
        spacing: 10
        Layout.fillWidth: true
        RowLayout {
            spacing: 14
            Layout.fillWidth: true
            Layout.leftMargin: 2
            SectionLabel { text: "Equalizer"; Accessible.role: Accessible.Heading; Accessible.name: text }
            Caption { text: overviewPage.m.eq.layers.text; Layout.fillWidth: true; elide: Text.ElideRight }
            Btn {
                objectName: "openEqualizer"
                text: "Open equalizer"
                enabled: true
                onClicked: overviewPage.m.page.setIndex(overviewPage.m.equalizerPage)
            }
        }
        Surface {
            objectName: "eqPreviewCard"
            pad: 10
            spacing: 0
            Layout.fillWidth: true
            EQGraphPreview {
                objectName: "eqPreview"
                graph: overviewPage.m.eq.curve
                implicitHeight: overviewPage.wide ? 120 : 110
                Layout.fillWidth: true
                Accessible.role: Accessible.Graphic
                Accessible.name: "Equalizer preview"
                Accessible.description: overviewPage.m.eq.curve ? overviewPage.m.eq.curve.accessibleDescription : ""
            }
        }
    }

    ColumnLayout {
        spacing: 8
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
            Picker {
                objectName: "monitorDevicePicker"
                m: overviewPage.m
                proxy: overviewPage.m.monitor.device
                glyph: Look.hasIcons ? overviewPage.m.glyphs.speaker : ""
                Layout.fillWidth: true
                Layout.minimumWidth: 150
                Layout.maximumWidth: 320
            }
            Caption {
                text: "Vol"
                Layout.leftMargin: 4
            }
            Fader {
                objectName: "monitorVolumeFader"
                proxy: overviewPage.m.monitor.volume
                // A drag lands on whole percents. The handle travels the width less its own
                // 16 and the slider's padding, so the minimum keeps a pixel per percent.
                snap: 1
                Layout.fillWidth: true
                Layout.preferredWidth: 150
                Layout.minimumWidth: 100 + 16 + leftPadding + rightPadding
                Layout.maximumWidth: 200
            }
            Caption {
                objectName: "monitorVolumeValue"
                text: Math.round(overviewPage.m.monitor.volume.value) + "%"
                Layout.preferredWidth: 36
            }
        }
        StatusText {
            objectName: "monitorStatusText"
            visible: text !== ""
            text: overviewPage.m.monitor.status.text
            color: overviewPage.m.monitor.status.state === "warn" ? Look.t.status_warn_text : Look.t.text_muted
            font.pixelSize: Look.fsCaption
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
        Flow {
            spacing: 12
            Layout.fillWidth: true
            Btn {
                objectName: "voiceSetupButton"
                proxy: overviewPage.m.presets.voiceSetup
                look: overviewPage.ov.recommendSetup ? "soft" : "plain"
            }
            Btn { proxy: overviewPage.m.presets.testSound }
            Btn { proxy: overviewPage.m.presets.autoEq }
            Btn {
                objectName: "compactWindowButton"
                proxy: overviewPage.m.presets.compactWindow
            }
        }
        StatusText {
            objectName: "setupLine"
            text: overviewPage.ov.setupLine
            font.pixelSize: Look.fsCaption
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
        Rectangle {
            implicitHeight: 1
            color: Look.t.panel_edge
            Layout.fillWidth: true
            Layout.topMargin: 2
        }
        // The window's shortcuts, read from its own actions; a narrow pane wraps them.
        Flow {
            objectName: "shortcutRow"
            spacing: 20
            Layout.fillWidth: true
            Repeater {
                model: overviewPage.m.shortcuts
                delegate: Row {
                    id: shortcut
                    required property var modelData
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
}
