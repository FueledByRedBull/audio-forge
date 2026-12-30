// Health page: what the stream is doing, in words, with the engine's counters behind a section.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

Page {
    id: healthPage
    objectName: "healthPage"
    // The shared model, and the bridge for the diagnostics export and the drop counter.
    required property var m
    required property QuickBridge ui
    Heading {
        objectName: "healthTitle"
        text: "Health"
        Layout.topMargin: 4
        Layout.leftMargin: 2
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Surface {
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
            text: healthPage.m.health.route.text
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
    }
    // Concise label/value row for runtime protection telemetry.
    component V130HealthRow: RowLayout {
        id: hRow
        property string label: ""
        property string value: ""
        property color valueColor: Look.t.text_primary
        spacing: 10
        Layout.fillWidth: true
        Accessible.role: Accessible.StaticText
        Accessible.name: hRow.label + ": " + hRow.value
        Caption {
            text: hRow.label
            color: Look.t.text_muted
            Layout.preferredWidth: 160
            Accessible.ignored: true
        }
        Text {
            textFormat: Text.PlainText
            text: hRow.value
            color: hRow.valueColor
            font.pixelSize: Look.fsBody
            font.features: { "tnum": 1 }
            wrapMode: Text.Wrap
            Layout.fillWidth: true
            Accessible.ignored: true
        }
    }

    Repeater {
        model: [["Signal", healthPage.m.health.signal], ["Stream", healthPage.m.health.stream]]
        delegate: Surface {
            id: group
            required property var modelData
            spacing: 10
            Layout.fillWidth: true
            Title { text: group.modelData[0] }
            Repeater {
                model: group.modelData[1]
                delegate: HealthRow {
                    required property var modelData
                    row: modelData
                    Layout.fillWidth: true
                }
            }
        }
    }
    Surface {
        id: v130Card
        objectName: "healthV130Card"
        readonly property var v: healthPage.m.v130 ?? null
        visible: !!v
        spacing: 10
        Layout.fillWidth: true
        Title { text: "Protection & runtime" }
        V130HealthRow {
            label: "Transport"
            value: !v130Card.v ? ""
                 : (v130Card.v.processingTransport === "direct_apo" ? "Direct APO" : "Virtual cable")
                   + (v130Card.v.processingTransport === "direct_apo"
                      ? " · " + v130Card.v.apoStatusLabel
                        + (v130Card.v.apoSlotLabel && v130Card.v.apoSlotLabel !== "None"
                           ? " · " + v130Card.v.apoSlotLabel : "")
                        + " · " + v130Card.v.apoFaultCount
                        + (v130Card.v.apoFaultCount === 1 ? " fault" : " faults")
                      : "")
            valueColor: v130Card.v && v130Card.v.apoFaultCount > 0
                        ? Look.t.status_bad_text : Look.t.text_primary
        }
        V130HealthRow {
            label: "Echo cancellation"
            value: v130Card.v ? v130Card.v.aecEvidenceText : ""
        }
        V130HealthRow {
            label: "DeepFilter runtime"
            value: v130Card.v ? v130Card.v.dfEvidenceText : ""
        }
        V130HealthRow {
            label: "VoiceGuard"
            value: v130Card.v ? v130Card.v.vgEvidenceText : ""
        }
        V130HealthRow {
            objectName: "healthMicLockRow"
            label: "Mic lock & apps"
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
        RowLayout {
            spacing: 10
            Layout.fillWidth: true
            V130HealthRow {
                label: "Restart breaker"
                value: v130Card.v ? v130Card.v.breakerSummary : ""
                valueColor: v130Card.v && v130Card.v.breakerTripped
                            ? Look.t.status_warn_text : Look.t.text_primary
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
        Layout.fillWidth: true
        Disclosure {
            id: details
            m: healthPage.m
            text: "Technical details"
            subject: "health"
            Layout.fillWidth: true
        }
        Caption {
            visible: details.open
            text: "Point at or Tab to Drops or Recovery for the engine's raw counters, which a support report can include."
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
        Caption {
            objectName: "healthEventTraceSummary"
            visible: details.open && !!healthPage.m.v130
            text: healthPage.m.v130 ? healthPage.m.v130.eventTraceSummary : ""
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            wrapMode: Text.Wrap
            Accessible.role: Accessible.StaticText
            Accessible.name: "Recent stream events: " + text
            Layout.fillWidth: true
        }
        RowLayout {
            visible: details.open
            spacing: 12
            onVisibleChanged: if (visible) fadeIn.restart()
            FadeIn on opacity { id: fadeIn }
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
            Item { Layout.fillWidth: true }
        }
    }
}
