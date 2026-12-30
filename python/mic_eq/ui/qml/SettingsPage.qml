// Settings page: the audio input choices, then a card of lines for each group of settings.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Templates as T

Page {
    id: settingsPage
    objectName: "settingsPage"
    // The shared model.
    required property var m
    // Cap card width on wide windows so labels stay close to their switches and chevrons.
    readonly property int cardMaxWidth: 760

    // The line that records the global mute shortcut: pressed, it takes the next key combination.
    // Esc, moving focus away or the page closing cancels. A combination the shortcut cannot use
    // keeps it recording and says why; one the desktop refuses ends it with the reason.
    component HotkeyRow: T.AbstractButton {
        id: field
        required property var p
        readonly property bool capturing: p.capturing
        implicitHeight: Math.max(44, lines.implicitHeight + 16)
        activeFocusOnTab: true
        focusPolicy: Qt.StrongFocus
        onClicked: if (!capturing) {
            forceActiveFocus(Qt.OtherFocusReason)  // the keys go to the item with focus
            p.begin()
        }
        onActiveFocusChanged: if (!activeFocus) p.cancel()
        // Recording let go of the global key; a hidden or removed row must not keep it away.
        onVisibleChanged: if (!visible) p.cancel()
        Component.onDestruction: if (p) p.cancel()
        Accessible.role: Accessible.Button
        Accessible.name: capturing ? "Mute shortcut: press the new key combination, or Escape to cancel" : p.text
        Accessible.description: p.error !== "" ? p.error : p.toolTip
        Hint { text: field.p.toolTip }
        // Window shortcuts must not take the keys being recorded.
        Keys.onShortcutOverride: event => { event.accepted = field.capturing }
        Keys.onPressed: event => {
            if (!field.capturing) {
                if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter) && !event.isAutoRepeat) {
                    field.p.begin()
                    event.accepted = true
                }
                return
            }
            event.accepted = true
            if (event.isAutoRepeat)
                return
            if (event.key === Qt.Key_Escape && event.modifiers === Qt.NoModifier)
                field.p.cancel()
            else
                field.p.submit(event.key, event.modifiers)
        }
        background: Rectangle {
            radius: Look.t.radiusControl
            color: field.hovered ? Look.t.control_surface_alt : "transparent"
            FocusRing { control: field; outset: 0 }
        }
        contentItem: ColumnLayout {
            id: lines
            spacing: 4
            RowLayout {
                spacing: 12
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "Mute shortcut"
                    color: Look.t.text_primary
                    font.pixelSize: Look.fsBody
                    elide: Text.ElideRight
                    leftPadding: 10
                    Layout.fillWidth: true
                }
                Rectangle {
                    implicitWidth: keys.implicitWidth + 20
                    implicitHeight: keys.implicitHeight + 10
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.width: field.capturing ? 2 : 1
                    border.color: field.capturing ? Look.t.accent : Look.t.control_edge
                    Layout.rightMargin: 10
                    Layout.maximumWidth: field.width / 2
                    Text {
                        id: keys
                        anchors.centerIn: parent
                        width: Math.min(implicitWidth, parent.width - 20)
                        textFormat: Text.PlainText
                        text: field.capturing ? "Press keys..." : field.p.shortcut
                        color: field.capturing ? Look.t.text_muted : Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        elide: Text.ElideRight
                    }
                }
            }
            Text {
                visible: text !== ""
                textFormat: Text.PlainText
                text: field.p.error !== "" ? field.p.error
                    : field.capturing ? "Press the new key combination with Ctrl, Alt, Shift or Win. Esc cancels." : ""
                color: field.p.error !== "" ? Look.t.status_bad_text : Look.t.text_muted
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                leftPadding: 10
                rightPadding: 10
                Layout.fillWidth: true
            }
        }
    }

    // Reusable v1.30 switch row using AudioForge's native SwitchButton.
    component V130SwitchRow: ColumnLayout {
        id: swRow
        property string label: ""
        property string note: ""
        property string switchName: ""
        property bool checkedState: false
        property bool controlEnabled: true
        signal toggleRequested(bool nextValue)
        spacing: 3
        Layout.fillWidth: true
        SwitchButton {
            objectName: swRow.switchName
            text: swRow.label
            on: swRow.checkedState
            enabled: swRow.controlEnabled
            live: swRow.controlEnabled
            Accessible.name: swRow.label
            Accessible.description: swRow.note
            onRequested: swRow.toggleRequested(!swRow.checkedState)
            Layout.leftMargin: 10
        }
        Caption {
            visible: swRow.note !== ""
            text: swRow.note
            font.pixelSize: Look.fsCaption
            wrapMode: Text.Wrap
            Layout.leftMargin: 50
            Layout.fillWidth: true
        }
    }

    // Reusable v1.30 fader row pairing Fader.qml with a tabular numeric readout.
    component V130FaderRow: ColumnLayout {
        id: fdRow
        property string label: ""
        property string readout: ""
        property var proxy: null
        property string faderName: ""
        property real snap: 0
        spacing: 4
        Layout.fillWidth: true
        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
            Text {
                textFormat: Text.PlainText
                text: fdRow.label
                color: Look.t.text_primary
                font.pixelSize: Look.fsBody
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Text {
                textFormat: Text.PlainText
                text: fdRow.readout
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }
        }
        Fader {
            objectName: fdRow.faderName
            proxy: fdRow.proxy
            snap: fdRow.snap
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
            Layout.maximumWidth: 540
        }
    }

    // Reusable compact segmented choice button with subtle selection styling.
    component V130ChoiceBtn: PushButton {
        id: choiceBtn
        property bool selected: false
        look: selected ? "primary" : "plain"
        checkable: true
        checked: selected
        onCheckedChanged: if (checked !== selected) {
            checked = Qt.binding(() => choiceBtn.selected)
        }
        Accessible.onToggleAction: click()
    }

    Heading {
        objectName: "settingsTitle"
        text: "Settings"
        Layout.topMargin: 4
        Layout.leftMargin: 2
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Surface {
        objectName: "settingsInputCard"
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth
        Title { text: "Audio input" }
        Repeater {
            model: settingsPage.m.settings.input
            delegate: ControlRow {
                required property var modelData
                m: settingsPage.m
                row: modelData
                Layout.maximumWidth: 560
                Layout.leftMargin: 10
            }
        }
    }
    Repeater {
        model: settingsPage.m.settings.cards
        delegate: Surface {
            id: menuCard
            required property var modelData
            objectName: "settingsCard_" + modelData.title.toLowerCase().replace(/\s+/g, "_")
            spacing: 2
            Layout.fillWidth: true
            Layout.maximumWidth: settingsPage.cardMaxWidth
            Title { text: menuCard.modelData.title; bottomPadding: 10 }
            Repeater {
                model: menuCard.modelData.rows
                delegate: Loader {
                    id: line
                    required property var modelData
                    visible: modelData.proxy.shown
                    Layout.fillWidth: true
                    sourceComponent: modelData.kind === "hotkey" ? hotkeyLine : settingLine
                    Component {
                        id: settingLine
                        SettingRow { m: settingsPage.m; row: line.modelData }
                    }
                    Component {
                        id: hotkeyLine
                        HotkeyRow { p: line.modelData.proxy }
                    }
                }
            }
        }
    }

    // Card 1: Audio transport, Direct APO management, and inline 2-second verify self-test.
    Surface {
        id: transportCard
        objectName: "settingsCard_audio_transport"
        readonly property var v: settingsPage.m.v130 ?? null
        visible: !!v
        spacing: 12
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth

        Title { text: "Audio transport" }

        Flow {
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 10
            V130ChoiceBtn {
                objectName: "transportVirtualCableBtn"
                text: "Virtual cable"
                selected: !!transportCard.v && transportCard.v.processingTransport === "virtual_cable"
                Accessible.name: "Use Virtual cable transport"
                onClicked: if (transportCard.v) transportCard.v.setProcessingTransport("virtual_cable")
            }
            V130ChoiceBtn {
                objectName: "transportDirectApoBtn"
                visible: !!transportCard.v && transportCard.v.isWindows
                text: "Direct APO"
                selected: !!transportCard.v && transportCard.v.processingTransport === "direct_apo"
                Accessible.name: "Use Direct APO transport"
                onClicked: if (transportCard.v) transportCard.v.setProcessingTransport("direct_apo")
            }
        }

        StatusText {
            objectName: "apoStatusEvidence"
            text: transportCard.v ? transportCard.v.apoEvidenceText : ""
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            color: transportCard.v && transportCard.v.apoFaultCount > 0
                   ? Look.t.status_bad_text
                   : transportCard.v && transportCard.v.apoAlive
                     ? Look.t.status_ok_text
                     : Look.t.text_muted
            wrapMode: Text.Wrap
            Layout.leftMargin: 10
            Layout.fillWidth: true
        }

        Flow {
            visible: !!transportCard.v && transportCard.v.isWindows
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 10
            PushButton {
                objectName: "apoInstallBtn"
                text: "Install Direct APO"
                look: !!transportCard.v && transportCard.v.processingTransport === "direct_apo" && !transportCard.v.apoInstalled
                      ? "primary" : "plain"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Install Direct APO"
                Accessible.description: "Installs the Direct APO on the selected microphone (requires Windows administrator approval)."
                onClicked: if (transportCard.v) transportCard.v.installDirectApo()
            }
            PushButton {
                objectName: "apoCanaryBtn"
                text: "Verify APO"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Verify Direct APO"
                Accessible.description: "Runs a quick non-elevated health check on the registered Direct APO."
                onClicked: if (transportCard.v) transportCard.v.runApoCanary()
            }
            PushButton {
                objectName: "apoReconcileBtn"
                text: "Reconcile"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Reconcile Direct APO"
                Accessible.description: "Repairs Direct APO registration entries (requires Windows administrator approval)."
                onClicked: if (transportCard.v) transportCard.v.reconcileDirectApo()
            }
            PushButton {
                objectName: "apoUninstallBtn"
                text: "Uninstall"
                look: "danger"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Uninstall Direct APO"
                Accessible.description: "Removes all journaled Direct APO registrations (requires Windows administrator approval)."
                onClicked: if (transportCard.v) transportCard.v.uninstallDirectApo()
            }
            PushButton {
                objectName: "apoResetFaultBtn"
                visible: !!transportCard.v && transportCard.v.apoFaultCount > 0
                text: "Reset fault latch"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Reset APO fault latch"
                onClicked: if (transportCard.v) transportCard.v.resetApoFaultLatch()
            }
        }

        V130SwitchRow {
            visible: !!transportCard.v && transportCard.v.isWindows
            switchName: "apoDisableRawSwitch"
            label: "Disable Windows RAW bypass"
            note: "Prevents apps from bypassing Direct APO processing with raw capture streams."
            checkedState: !!transportCard.v && transportCard.v.apoDisableRawBypass
            controlEnabled: !!transportCard.v && !transportCard.v.apoActionBusy
            onToggleRequested: next => { if (transportCard.v) transportCard.v.setApoDisableRawBypass(next) }
        }

        RowLayout {
            objectName: "apoRawPolicyPendingRow"
            visible: !!transportCard.v && transportCard.v.isWindows && transportCard.v.apoRawPolicyPending
            spacing: 10
            Layout.fillWidth: true
            Layout.leftMargin: 50
            Layout.rightMargin: 10
            onVisibleChanged: if (visible) rawPendingFade.restart()
            FadeIn on opacity { id: rawPendingFade }
            Caption {
                objectName: "apoRawPolicyHint"
                text: transportCard.v ? transportCard.v.apoRawPolicyHint : ""
                color: Look.t.status_warn_text
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                Layout.fillWidth: true
            }
            PushButton {
                objectName: "apoRawPolicyApplyBtn"
                text: "Apply now"
                look: "soft"
                enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                Accessible.name: "Apply Windows RAW policy change"
                Accessible.description: "Reinstalls Direct APO with the updated Windows RAW bypass setting (requires administrator approval)."
                onClicked: if (transportCard.v) transportCard.v.installDirectApo()
            }
        }

        StatusText {
            objectName: "apoActionMessage"
            visible: text !== ""
            text: transportCard.v ? transportCard.v.apoActionMessage : ""
            font.pixelSize: Look.fsCaption
            color: transportCard.v && !transportCard.v.apoActionOk
                   ? Look.t.status_bad_text : Look.t.text_muted
            wrapMode: Text.Wrap
            Layout.leftMargin: 10
            Layout.fillWidth: true
            onTextChanged: if (text !== "") apoMsgFade.restart()
            FadeIn on opacity { id: apoMsgFade }
        }

        Rectangle {
            implicitHeight: 1
            color: Look.t.panel_edge
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
        }

        ColumnLayout {
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
            Text {
                textFormat: Text.PlainText
                text: "Verify self-test (2 s)"
                color: Look.t.text_primary
                font.pixelSize: Look.fsBody
                font.weight: Font.DemiBold
                Accessible.role: Accessible.Heading
                Accessible.name: text
            }
            Flow {
                spacing: 8
                Layout.fillWidth: true
                PushButton {
                    objectName: "verifyVoiceBtn"
                    text: "Voice check (2 s)"
                    look: !!transportCard.v && transportCard.v.apoInstalled ? "primary" : "plain"
                    enabled: !!transportCard.v && !transportCard.v.verifyBusy
                    Accessible.name: "Run 2-second voice check"
                    Accessible.description: "Records 2 seconds of speech and verifies Direct APO block flow and fault counts."
                    onClicked: if (transportCard.v) transportCard.v.runApoVoiceCheck()
                }
                PushButton {
                    objectName: "verifyEchoBtn"
                    text: "Echo probe (2 s)"
                    enabled: !!transportCard.v && !transportCard.v.verifyBusy
                    Accessible.name: "Run 2-second echo cancellation probe"
                    Accessible.description: "Plays a short speech-band burst and measures echo return loss enhancement and delay."
                    onClicked: if (transportCard.v) transportCard.v.runAecEchoProbe()
                }
                PushButton {
                    objectName: "verifyListenBtn"
                    text: "Listen back"
                    enabled: !!transportCard.v && transportCard.v.verifyHasRecording && !transportCard.v.verifyBusy
                    Accessible.name: "Listen back to self-test recording"
                    onClicked: if (transportCard.v) transportCard.v.playVerifyRecording()
                }
            }
            ProgressTrack {
                objectName: "verifyProgressTrack"
                visible: !!transportCard.v && transportCard.v.verifyBusy
                fraction: transportCard.v ? transportCard.v.verifyProgress : 0
                busy: !!transportCard.v && transportCard.v.verifyBusy && transportCard.v.verifyProgress <= 0.01
                Accessible.name: transportCard.v && transportCard.v.verifyStatusText !== ""
                                 ? transportCard.v.verifyStatusText : "Self-test progress"
                Layout.fillWidth: true
                Layout.maximumWidth: 360
            }
            StatusText {
                objectName: "verifySummaryText"
                visible: !!transportCard.v && (transportCard.v.verifyBusy || transportCard.v.verifyHasResult)
                text: !transportCard.v ? ""
                    : transportCard.v.verifyBusy ? transportCard.v.verifyStatusText
                    : transportCard.v.verifySummary
                font.pixelSize: Look.fsCaption
                color: !transportCard.v || transportCard.v.verifyBusy ? Look.t.text_muted
                     : transportCard.v.verifyPassed ? Look.t.status_ok_text : Look.t.status_warn_text
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            Text {
                objectName: "verifyMetricsText"
                visible: !!transportCard.v && !transportCard.v.verifyBusy
                         && (transportCard.v.verifyErleText !== "" || transportCard.v.verifyDelayText !== "")
                textFormat: Text.PlainText
                text: !transportCard.v ? ""
                    : [transportCard.v.verifyErleText, transportCard.v.verifyDelayText]
                      .filter(item => item !== "").join(" · ")
                color: Look.t.text_primary
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                wrapMode: Text.Wrap
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                Layout.fillWidth: true
            }
            Caption {
                visible: !!transportCard.v && !transportCard.v.verifyBusy && transportCard.v.verifyDetails !== ""
                text: transportCard.v ? transportCard.v.verifyDetails : ""
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }
    }

    // Card 2: Echo cancellation (AEC3), DeepFilter v1.30, and VoiceGuard opt-in protections.
    Surface {
        id: protectionCard
        objectName: "settingsCard_voice_protection"
        readonly property var v: settingsPage.m.v130 ?? null
        visible: !!v
        spacing: 12
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth

        Title { text: "Echo cancellation & voice protection" }

        V130SwitchRow {
            switchName: "aecEnabledSwitch"
            label: "Echo cancellation (AEC3)"
            note: "Cancels speaker bleed from your microphone during calls."
            checkedState: !!protectionCard.v && protectionCard.v.aecEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setAecEnabled(next) }
        }

        StatusText {
            objectName: "aecEvidenceText"
            text: protectionCard.v ? protectionCard.v.aecEvidenceText : ""
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            color: protectionCard.v && protectionCard.v.aecEnabled && protectionCard.v.aecActive
                   ? Look.t.status_ok_text : Look.t.text_muted
            wrapMode: Text.Wrap
            Layout.leftMargin: 50
            Layout.fillWidth: true
        }

        Flow {
            id: aecModeRow
            visible: !!protectionCard.v && protectionCard.v.aecEnabled
            opacity: visible ? 1 : 0
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 50
            Behavior on opacity {
                NumberAnimation { duration: Look.t.motionCrossfade; easing.type: Easing.OutCubic }
            }
            Repeater {
                model: [
                    { key: "conservative", label: "Conservative" },
                    { key: "moderate", label: "Moderate" },
                    { key: "aggressive", label: "Aggressive" }
                ]
                delegate: V130ChoiceBtn {
                    required property var modelData
                    objectName: "aecMode_" + modelData.key
                    text: modelData.label
                    selected: !!protectionCard.v && protectionCard.v.aecSuppressionMode === modelData.key
                    Accessible.name: "AEC suppression mode " + modelData.label
                    onClicked: if (protectionCard.v) protectionCard.v.setAecSuppressionMode(modelData.key)
                }
            }
        }

        Rectangle {
            implicitHeight: 1
            color: Look.t.panel_edge
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
        }

        V130SwitchRow {
            switchName: "dfVoiceHoldSwitch"
            label: "DeepFilter Voice Hold"
            note: "Preserves quiet trailing syllables when DeepFilter reduces background noise."
            checkedState: !!protectionCard.v && protectionCard.v.dfVoiceHoldEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setDfVoiceHoldEnabled(next) }
        }

        V130SwitchRow {
            switchName: "dfAdaptiveLadderSwitch"
            label: "DeepFilter adaptive CPU ladder"
            note: "Steps down suppression complexity automatically under heavy CPU load."
            checkedState: !!protectionCard.v && protectionCard.v.dfAdaptiveLadderEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setDfAdaptiveLadderEnabled(next) }
        }

        StatusText {
            objectName: "dfEvidenceText"
            text: protectionCard.v ? protectionCard.v.dfEvidenceText : ""
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            wrapMode: Text.Wrap
            Layout.leftMargin: 50
            Layout.fillWidth: true
        }

        Rectangle {
            implicitHeight: 1
            color: Look.t.panel_edge
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
        }

        V130SwitchRow {
            switchName: "vgClickDuckingSwitch"
            label: "Click ducking"
            note: "Softens sharp keyboard and mouse clicks without muting speech."
            checkedState: !!protectionCard.v && protectionCard.v.vgClickDuckingEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgClickDuckingEnabled(next) }
        }

        V130SwitchRow {
            switchName: "vgPopGuardSwitch"
            label: "Pop guard"
            note: "Temporarily raises the high-pass filter when plosive puffs hit the capsule."
            checkedState: !!protectionCard.v && protectionCard.v.vgPopGuardEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgPopGuardEnabled(next) }
        }

        V130SwitchRow {
            switchName: "vgSpeechProtectionSwitch"
            label: "Speech-protection dry blend"
            note: "Blends dry voice back in when suppression exceeds your maximum attenuation limit."
            checkedState: !!protectionCard.v && protectionCard.v.vgSpeechProtectionEnabled
            onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgSpeechProtectionEnabled(next) }
        }

        StatusText {
            objectName: "vgEvidenceText"
            text: protectionCard.v ? protectionCard.v.vgEvidenceText : ""
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            wrapMode: Text.Wrap
            Layout.leftMargin: 50
            Layout.fillWidth: true
        }

        Disclosure {
            id: tuningDisclosure
            objectName: "voiceProtectionTuningDisclosure"
            m: settingsPage.m
            text: "Echo & protection tuning"
            subject: "voice protection"
            Layout.fillWidth: true
        }

        ColumnLayout {
            visible: tuningDisclosure.open
            spacing: 12
            Layout.fillWidth: true
            onVisibleChanged: if (visible) tuningFade.restart()
            FadeIn on opacity { id: tuningFade }

            V130FaderRow {
                faderName: "aecFixedDelayFader"
                label: "Fixed echo delay"
                readout: protectionCard.v
                         ? (protectionCard.v.aecFixedDelayMs <= 0.1
                            ? "Auto" : Math.round(protectionCard.v.aecFixedDelayMs) + " ms")
                         : "Auto"
                proxy: protectionCard.v ? protectionCard.v.aecFixedDelayProxy : null
                snap: 1
            }

            V130FaderRow {
                faderName: "vgClickMaxFader"
                label: "Click ducking limit"
                readout: protectionCard.v
                         ? protectionCard.v.vgClickMaxAttenuationDb.toFixed(1) + " dB" : "12.0 dB"
                proxy: protectionCard.v ? protectionCard.v.vgClickMaxProxy : null
                snap: 0.5
            }

            V130FaderRow {
                faderName: "vgPopMaxFader"
                label: "Pop guard high-pass limit"
                readout: protectionCard.v
                         ? Math.round(protectionCard.v.vgPopMaxHpfHz) + " Hz" : "150 Hz"
                proxy: protectionCard.v ? protectionCard.v.vgPopMaxProxy : null
                snap: 5
            }

            V130FaderRow {
                faderName: "vgMaxSpeechFader"
                label: "Speech protection ceiling"
                readout: protectionCard.v
                         ? protectionCard.v.vgMaxSpeechAttenuationDb.toFixed(1) + " dB" : "15.0 dB"
                proxy: protectionCard.v ? protectionCard.v.vgMaxSpeechProxy : null
                snap: 0.5
            }
        }
    }

    // Card 3: Automation, Windows lifecycle hooks, floating status pill, and per-app preset rules.
    Surface {
        id: automationCard
        objectName: "settingsCard_automation_desktop"
        readonly property var v: settingsPage.m.v130 ?? null
        visible: !!v
        spacing: 12
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth

        Title { text: "Automation & desktop" }

        V130SwitchRow {
            visible: !!automationCard.v && automationCard.v.isWindows
            switchName: "micVolumeLockSwitch"
            label: "Keep mic gain locked"
            note: "Restores your microphone level if another app changes Windows capture volume."
            checkedState: !!automationCard.v && automationCard.v.micVolumeLockEnabled
            onToggleRequested: next => { if (automationCard.v) automationCard.v.setMicVolumeLockEnabled(next) }
        }

        ColumnLayout {
            visible: !!automationCard.v && automationCard.v.isWindows && automationCard.v.micVolumeLockEnabled
            spacing: 6
            Layout.fillWidth: true
            Layout.leftMargin: 40
            onVisibleChanged: if (visible) lockFade.restart()
            FadeIn on opacity { id: lockFade }
            V130FaderRow {
                faderName: "micVolumeLockFader"
                label: "Target microphone level"
                readout: automationCard.v
                         ? Math.round(automationCard.v.micVolumeLockPercent) + "%" : "80%"
                proxy: automationCard.v ? automationCard.v.micVolumeLockProxy : null
                snap: 1
            }
            StatusText {
                objectName: "micVolumeLockEvidence"
                text: automationCard.v
                      ? "Restored " + automationCard.v.micVolumeLockRestores
                        + (automationCard.v.micVolumeLockRestores === 1 ? " time" : " times")
                      : ""
                font.pixelSize: Look.fsCaption
                font.features: { "tnum": 1 }
                Layout.leftMargin: 10
                Layout.fillWidth: true
            }
        }

        V130SwitchRow {
            visible: !!automationCard.v && automationCard.v.isWindows
            switchName: "autoMuteOnLockSwitch"
            label: "Auto-mute on screen lock"
            note: "Mutes output automatically while Windows is locked."
            checkedState: !!automationCard.v && automationCard.v.autoMuteOnScreenLock
            onToggleRequested: next => { if (automationCard.v) automationCard.v.setAutoMuteOnScreenLock(next) }
        }

        V130SwitchRow {
            visible: !!automationCard.v && automationCard.v.isWindows
            switchName: "powerReleaseOnLockSwitch"
            label: "Release audio on sleep or lock"
            note: "Stops the audio stream cleanly during sleep or lock and resumes afterward."
            checkedState: !!automationCard.v && automationCard.v.powerReleaseOnLock
            onToggleRequested: next => { if (automationCard.v) automationCard.v.setPowerReleaseOnLock(next) }
        }

        V130SwitchRow {
            visible: !!automationCard.v && automationCard.v.isWindows
            switchName: "gameModePauseUiSwitch"
            label: "Pause UI meters during fullscreen games"
            note: "Keeps audio running while pausing meter redraws for lower overhead."
            checkedState: !!automationCard.v && automationCard.v.gameModePauseUi
            onToggleRequested: next => { if (automationCard.v) automationCard.v.setGameModePauseUi(next) }
        }

        V130SwitchRow {
            visible: !!automationCard.v && automationCard.v.isWindows
            switchName: "statusPillSwitch"
            label: "Floating status pill"
            note: "Shows a compact always-on-top live/mute indicator in the chosen screen corner."
            checkedState: !!automationCard.v && automationCard.v.statusPillEnabled
            onToggleRequested: next => { if (automationCard.v) automationCard.v.setStatusPillEnabled(next) }
        }

        Flow {
            visible: !!automationCard.v && automationCard.v.isWindows && automationCard.v.statusPillEnabled
            spacing: 8
            Layout.fillWidth: true
            Layout.leftMargin: 50
            Repeater {
                model: [
                    { key: "top_left", label: "Top left" },
                    { key: "top_right", label: "Top right" },
                    { key: "bottom_left", label: "Bottom left" },
                    { key: "bottom_right", label: "Bottom right" }
                ]
                delegate: V130ChoiceBtn {
                    required property var modelData
                    objectName: "statusPillCorner_" + modelData.key
                    text: modelData.label
                    selected: !!automationCard.v && automationCard.v.statusPillCorner === modelData.key
                    Accessible.name: "Status pill corner " + modelData.label
                    onClicked: if (automationCard.v) automationCard.v.setStatusPillCorner(modelData.key)
                }
            }
        }

        Disclosure {
            id: rulesDisclosure
            objectName: "appPresetRulesDisclosure"
            m: settingsPage.m
            text: "Per-app preset rules"
            subject: "automation"
            Layout.fillWidth: true
        }

        ColumnLayout {
            visible: rulesDisclosure.open
            spacing: 10
            Layout.fillWidth: true
            onVisibleChanged: if (visible) rulesFade.restart()
            FadeIn on opacity { id: rulesFade }

            V130SwitchRow {
                switchName: "appPresetRestoreSwitch"
                label: "Restore previous preset when the app closes"
                checkedState: !!automationCard.v && automationCard.v.appPresetRestoreOnExit
                onToggleRequested: next => { if (automationCard.v) automationCard.v.setAppPresetRestoreOnExit(next) }
            }

            Repeater {
                model: automationCard.v ? automationCard.v.appPresetRules : []
                delegate: RowLayout {
                    id: ruleRow
                    required property var modelData
                    required property int index
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    SwitchButton {
                        objectName: "appRuleToggle_" + ruleRow.index
                        text: ""
                        on: !!ruleRow.modelData.enabled
                        Accessible.name: "Enable rule for " + ruleRow.modelData.process_name
                        onRequested: {
                            if (automationCard.v)
                                automationCard.v.toggleAppPresetRule(ruleRow.index, !ruleRow.modelData.enabled)
                        }
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: ruleRow.modelData.process_name
                        color: Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        elide: Text.ElideRight
                        Layout.preferredWidth: 160
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: ruleRow.modelData.preset_id
                        color: Look.t.text_muted
                        font.pixelSize: Look.fsCaption
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    PushButton {
                        objectName: "appRuleRemove_" + ruleRow.index
                        text: "Remove"
                        Accessible.name: "Remove rule for " + ruleRow.modelData.process_name
                        onClicked: if (automationCard.v) automationCard.v.removeAppPresetRule(ruleRow.index)
                    }
                }
            }

            Caption {
                visible: !!automationCard.v && automationCard.v.appPresetRules.length === 0
                text: "No app rules yet. Match a process name such as discord.exe to switch presets automatically."
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Layout.leftMargin: 10
                Layout.fillWidth: true
            }

            RowLayout {
                spacing: 8
                Layout.fillWidth: true
                Layout.leftMargin: 10
                Layout.rightMargin: 10
                InputField {
                    id: ruleProcessInput
                    objectName: "appRuleProcessInput"
                    placeholderText: "discord.exe"
                    Accessible.role: Accessible.EditableText
                    Accessible.name: "Process name for app preset rule"
                    Layout.preferredWidth: 170
                }
                InputField {
                    id: rulePresetInput
                    objectName: "appRulePresetInput"
                    placeholderText: "builtin:broadcast"
                    Accessible.role: Accessible.EditableText
                    Accessible.name: "Preset identifier for app preset rule"
                    Layout.fillWidth: true
                }
                PushButton {
                    objectName: "appRuleAddBtn"
                    text: "Add rule"
                    enabled: ruleProcessInput.text.trim() !== "" && rulePresetInput.text.trim() !== ""
                    Accessible.name: "Add app preset rule"
                    onClicked: {
                        if (!automationCard.v)
                            return
                        if (automationCard.v.addAppPresetRule(
                                ruleProcessInput.text.trim(),
                                rulePresetInput.text.trim(),
                                0)) {
                            ruleProcessInput.text = ""
                            rulePresetInput.text = ""
                        }
                    }
                }
            }

            Caption {
                objectName: "appRuleErrorText"
                visible: !!automationCard.v && automationCard.v.appRuleError !== ""
                text: automationCard.v ? automationCard.v.appRuleError : ""
                color: Look.t.status_warn_text
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                Layout.leftMargin: 10
                Layout.rightMargin: 10
                Layout.fillWidth: true
                onVisibleChanged: if (visible) ruleErrFade.restart()
                FadeIn on opacity { id: ruleErrFade }
            }
        }
    }
}
