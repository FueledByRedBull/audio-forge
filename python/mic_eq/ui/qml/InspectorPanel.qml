// One stage in the inspector: its switch, its controls and readings, and what it is for.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

ColumnLayout {
    id: panel
    // The shared model and the bridge (for the level history).
    required property var m
    required property QuickBridge ui
    // A stage of `m.stages`, or the Input cleanup card.
    required property var modelData
    readonly property alias card: panel.modelData
    // The colour of the glass this lies on; the controls fade into it at the page's edges.
    property color surface: Look.t.app_surface
    // Optional v1.30 reactive bridge; guarded so test stubs without v130 stay error-free.
    readonly property var v130: panel.m && panel.m.v130 ? panel.m.v130 : null
    // Whether DeepFilterNet is currently selected in the Noise suppression stage.
    readonly property bool dfBackendActive: {
        if (!panel.card || panel.card.key !== "suppression")
            return false
        const rows = panel.card.rows ? panel.card.rows : []
        for (let i = 0; i < rows.length; ++i) {
            const row = rows[i]
            if (row.kind === "combo" && row.proxy) {
                const raw = row.proxy.text !== undefined && row.proxy.text !== ""
                            ? row.proxy.text
                            : (row.proxy.items && row.proxy.index >= 0
                               ? row.proxy.items[row.proxy.index] : "")
                return String(raw).toLowerCase().indexOf("deepfilter") >= 0
            }
        }
        return false
    }
    // Where keyboard focus lands when the panel opens.
    readonly property Item first: card.toggle ? onSwitch : closeButton
    signal closeRequested(int reason)
    spacing: 0

    // Compact live telemetry capsule for inspector sub-sections.
    component InspectorStatusPill: Rectangle {
        id: pill
        property string text: ""
        property string state: "idle"
        implicitWidth: pillLabel.implicitWidth + 16
        implicitHeight: 20
        radius: 10
        color: Look.statusSurface(pill.state)
        border.color: Look.statusBorder(pill.state)
        Accessible.role: Accessible.StaticText
        Accessible.name: pill.text
        Text {
            id: pillLabel
            anchors.centerIn: parent
            textFormat: Text.PlainText
            text: pill.text
            color: Look.statusText(pill.state)
            font.pixelSize: Look.fsCaption
            font.features: { "tnum": 1 }
            Accessible.ignored: true
        }
    }

    component InspectorV130Switch: RowLayout {
        id: swItem
        property string switchName: ""
        property string label: ""
        property string note: ""
        property string badge: ""
        property string stateTag: ""
        property bool checkedState: false
        property bool dimmedControl: false
        spacing: 8
        Layout.fillWidth: true
        signal toggleRequested()
        ColumnLayout {
            spacing: 1
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignVCenter
            Flow {
                spacing: 6
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: swItem.label
                    color: swItem.dimmedControl ? Look.t.text_muted : Look.t.text_primary
                    font.pixelSize: Look.fsBody + 1
                    font.weight: Font.Medium
                    wrapMode: Text.Wrap
                    Accessible.ignored: true
                }
                Rectangle {
                    visible: swItem.badge !== ""
                    implicitWidth: badgeText.implicitWidth + 10
                    implicitHeight: badgeText.implicitHeight + 4
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.color: Look.t.border_strong
                    Accessible.ignored: true
                    Text {
                        id: badgeText
                        anchors.centerIn: parent
                        textFormat: Text.PlainText
                        text: swItem.badge
                        color: Look.t.text_muted
                        font.pixelSize: Look.fsCaption
                        Accessible.ignored: true
                    }
                }
            }
            Caption {
                visible: swItem.note !== ""
                text: swItem.note
                color: Look.t.text_muted
                font.pixelSize: Look.fsBody
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Accessible.ignored: true
            }
        }
        Rectangle {
            visible: swItem.stateTag !== ""
            implicitWidth: stateTagText.implicitWidth + 10
            implicitHeight: 20
            radius: 10
            color: Look.t.control_surface_alt
            border.color: Look.t.border_strong
            Layout.alignment: Qt.AlignVCenter
            Accessible.ignored: true
            Text {
                id: stateTagText
                anchors.centerIn: parent
                textFormat: Text.PlainText
                text: swItem.stateTag
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                Accessible.ignored: true
            }
        }
        SwitchButton {
            objectName: swItem.switchName
            text: ""
            on: swItem.checkedState
            opacity: swItem.dimmedControl ? 0.52 : 1.0
            Accessible.name: swItem.label
                + (swItem.badge !== "" ? " (" + swItem.badge + ")" : "")
                + (swItem.stateTag !== "" ? ", " + swItem.stateTag : "")
            Accessible.description: swItem.note
            onRequested: swItem.toggleRequested()
            Layout.alignment: Qt.AlignVCenter
        }
    }

    component InspectorV130Fader: ColumnLayout {
        id: fdItem
        property string faderName: ""
        property string label: ""
        property string readout: ""
        property var proxy: null
        property real snap: 0
        spacing: 4
        Layout.fillWidth: true
        RowLayout {
            spacing: 8
            Layout.fillWidth: true
            Text {
                textFormat: Text.PlainText
                text: fdItem.label
                color: Look.t.text_primary
                font.pixelSize: Look.fsBody
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Text {
                textFormat: Text.PlainText
                text: fdItem.readout
                color: Look.t.text_muted
                font.pixelSize: Look.fsBody
                font.features: { "tnum": 1 }
                Accessible.ignored: true
            }
        }
        Fader {
            objectName: fdItem.faderName
            proxy: fdItem.proxy
            snap: fdItem.snap
            Layout.fillWidth: true
        }
    }

    component InspectorModeChoice: KeyButton {
        id: modeBtn
        property bool current: false
        implicitWidth: Math.max(modeMetrics.advanceWidth, modeLabel.implicitWidth) + 20
        implicitHeight: 26
        focusPolicy: Qt.StrongFocus
        Accessible.role: Accessible.RadioButton
        Accessible.name: text
        Accessible.checkable: true
        Accessible.checked: current
        TextMetrics {
            id: modeMetrics
            text: modeBtn.text
            font.pixelSize: Look.fsBody
            font.weight: Font.DemiBold
        }
        background: Rectangle {
            radius: Look.t.radiusControl
            color: modeBtn.pressed ? Look.t.control_pressed
                 : modeBtn.current ? Look.t.control_pressed
                 : modeBtn.hovered ? Look.t.control_surface_alt : "transparent"
            border.width: modeBtn.current ? 1 : 0
            border.color: !modeBtn.current ? "transparent"
                        : Look.t.highContrast ? Look.t.hover_text : Look.t.control_edge
            scale: modeBtn.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
            Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
            Behavior on scale {
                enabled: !Look.reducedMotion
                SpringAnimation {
                    spring: Look.t.springPress.spring
                    damping: Look.t.springPress.damping
                    mass: Look.t.springPress.mass
                    epsilon: Look.t.springPress.epsilon
                }
            }
            Rectangle {
                x: Math.max(3, parent.radius)
                y: 1
                width: Math.max(0, parent.width - 2 * x)
                height: 1
                color: Qt.alpha(Look.t.card_highlight, 0.55)
                visible: modeBtn.current && !Look.t.highContrast
                Accessible.ignored: true
            }
            FocusRing { control: modeBtn; outset: 0 }
        }
        contentItem: Text {
            id: modeLabel
            text: modeBtn.text
            textFormat: Text.PlainText
            color: modeBtn.current ? Look.t.hover_text
                 : modeBtn.hovered ? Look.t.text_primary : Look.t.text_muted
            font.pixelSize: Look.fsBody
            font.weight: modeBtn.current ? Font.DemiBold : Font.Normal
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }
    RowLayout {
        spacing: 10
        Layout.fillWidth: true
        Layout.margins: 18
        Layout.topMargin: 14
        Layout.bottomMargin: 6
        Text {
            text: panel.card.name
            textFormat: Text.PlainText
            color: Look.t.text_primary
            font.pixelSize: Look.fsHeading
            font.weight: Font.DemiBold
            elide: Text.ElideRight
            Layout.fillWidth: true
            Accessible.role: Accessible.Heading
            Accessible.name: text
        }
        // The key that does what the cross does.
        Row {
            spacing: 8
            Layout.alignment: Qt.AlignVCenter
            EscChip { anchors.verticalCenter: parent.verticalCenter }
            CloseCross {
                id: closeButton
                anchors.verticalCenter: parent.verticalCenter
                Accessible.name: "Close " + panel.card.name
                onClicked: panel.closeRequested(visualFocus ? Qt.TabFocusReason : Qt.MouseFocusReason)
            }
        }
    }
    RowLayout {
        visible: !!panel.card.toggle
        spacing: 12
        Layout.fillWidth: true
        Layout.leftMargin: 18
        Layout.rightMargin: 18
        Layout.bottomMargin: 10
        // Said in words, so the state does not rest on the switch's colour.
        StatusText {
            text: panel.card.name + (panel.card.toggle && panel.card.toggle.checked ? " is on" : " is off")
            color: Look.t.text_primary
            Layout.fillWidth: true
        }
        Toggle { id: onSwitch; proxy: panel.card.toggle }
    }
    Rectangle {
        implicitHeight: 1
        color: Look.t.glass_edge
        Layout.fillWidth: true
    }
    Item {
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.topMargin: 8
        Page {
            id: inspectorScrollPage
            anchors.fill: parent
            leftInset: 18
            rightInset: inspectorScrollPage.contentHeight > inspectorScrollPage.height ? 22 : 16
            spacing: 8
            scrollName: panel.card.name + " scroll bar"
            edgeColor: panel.surface
            // The lines above and below already divide it from the header and the footer.
            edgeDividers: false
            StatusChip {
                proxy: panel.card.alert
                visible: !!proxy && (proxy.state === "warn" || proxy.state === "bad")
                Layout.fillWidth: true
            }
            Repeater {
                // A row marked `lead` (a stage's live reading) shows above the controls.
                // For Input cleanup, match Settings order: Input mode before Cleanup.
                // For Noise suppression under RNNoise, tuck DeepFilter-only Attenuation limit
                // inside DeepFilter options so inactive backend controls do not crowd active ones.
                model: {
                    const lead = panel.card.rows.filter(row => !!row.lead)
                    let rest = panel.card.rows.filter(row => !row.lead)
                    if (panel.card.key === "cleanup") {
                        const inputMode = rest.filter(row => row.label === "Input mode")
                        const other = rest.filter(row => row.label !== "Input mode")
                        return lead.concat(inputMode, other)
                    }
                    if (panel.card.key === "suppression" && !panel.dfBackendActive) {
                        rest = rest.filter(row => String(row.label || "").indexOf("Attenuation") !== 0)
                    }
                    return lead.concat(rest)
                }
                delegate: ControlRow {
                    required property var modelData
                    m: panel.m
                    row: modelData
                    Layout.fillWidth: true
                }
            }
        ColumnLayout {
            visible: panel.card.trace && panel.ui.levels.length > 1
            spacing: 5
            Layout.fillWidth: true
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 62
                radius: Look.t.radiusControl
                color: Look.t.data_surface
                border.color: Look.t.highContrast ? Look.t.control_edge : Look.t.panel_edge
                LevelTrace {
                    points: panel.ui.levels
                    anchors.fill: parent
                    anchors.leftMargin: 4
                    anchors.rightMargin: 4
                    anchors.topMargin: 6
                    anchors.bottomMargin: 6
                    Accessible.role: Accessible.Graphic
                    Accessible.name: "Input and output level history"
                }
            }
            RowLayout {
                Layout.fillWidth: true
                spacing: 14
                Repeater {
                    model: [["Input", Look.t.text_muted, false], ["Output", Look.t.accent, true]]
                    delegate: Row {
                        id: key
                        required property var modelData
                        spacing: 6
                        // The swatch is the line as drawn: output is dashed (two 6 px dashes, 3 px apart).
                        Row {
                            spacing: 3
                            anchors.verticalCenter: parent.verticalCenter
                            Repeater {
                                model: key.modelData[2] ? 2 : 1
                                delegate: Rectangle {
                                    width: key.modelData[2] ? 6 : 15
                                    height: 2
                                    color: key.modelData[1]
                                }
                            }
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: parent.modelData[0]
                            color: Look.t.text_primary
                            font.pixelSize: Look.fsBody
                            font.weight: Font.Medium
                        }
                    }
                }
                Item { Layout.fillWidth: true }
                Text {
                    textFormat: Text.PlainText
                    text: "0 to -60 dB · 6 s"
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsCaption
                    font.weight: Font.Medium
                    font.features: { "tnum": 1 }
                    Accessible.ignored: true
                }
            }
        }
        Disclosure {
            id: more
            m: panel.m
            text: "Advanced"
            subject: panel.card.name
            visible: panel.card.advanced.length > 0
            Layout.fillWidth: true
        }
        Repeater {
            model: more.open ? panel.card.advanced : []
            delegate: ControlRow {
                required property var modelData
                m: panel.m
                row: modelData
                Layout.fillWidth: true
                FadeIn on opacity {}
            }
        }
        StatusChip {
            proxy: panel.card.readout ?? null
            visible: !!proxy
            Layout.fillWidth: true
        }
        // Echo cancellation (AEC3) surfaced directly inside the Input cleanup inspector.
        // Stage-gated via Loader so the other 6 stage panels never instantiate dead copies.
        Loader {
            id: aecSectionLoader
            active: panel.card.key === "cleanup" && panel.v130 !== null
            visible: active
            Layout.fillWidth: true
            Layout.topMargin: 2
            sourceComponent: Component {
        ColumnLayout {
            id: aecSection
            objectName: "inspectorAecSection"
            width: aecSectionLoader.width
            spacing: 10
            Layout.fillWidth: true
            Layout.topMargin: 2
            Rectangle {
                implicitHeight: 1
                color: Look.t.glass_edge
                Layout.fillWidth: true
            }
            ColumnLayout {
                spacing: 2
                Layout.fillWidth: true
                RowLayout {
                    id: aecHeaderRow
                    spacing: 8
                    Layout.fillWidth: true
                    SectionLabel {
                        text: "Echo cancellation (AEC3)"
                        font.pixelSize: Look.fsLead
                        color: Look.t.text_primary
                        wrapMode: Text.Wrap
                        Layout.maximumWidth: aecHeaderRow.width > 0
                            ? Math.max(80, aecHeaderRow.width - aecStatusPill.implicitWidth - aecSwitch.implicitWidth - 24)
                            : Number.POSITIVE_INFINITY
                        Layout.alignment: Qt.AlignVCenter
                        Accessible.role: Accessible.Heading
                        Accessible.name: text
                    }
                    InspectorStatusPill {
                        id: aecStatusPill
                        objectName: "inspectorAecStatusPill"
                        visible: !panel.v130 || !panel.v130.aecEnabled
                                 || !panel.v130.aecActive || panel.v130.aecAuxUnderruns > 0
                        state: !panel.v130 || !panel.v130.aecEnabled ? "idle"
                             : panel.v130.aecAuxUnderruns > 0 ? "warn"
                             : panel.v130.aecActive ? "ok"
                             : "idle"
                        text: !panel.v130 || !panel.v130.aecEnabled ? "Off"
                            : panel.v130.aecActive ? "Active"
                            : "Standby"
                        Layout.alignment: Qt.AlignVCenter
                    }
                    Item { Layout.fillWidth: true }
                    SwitchButton {
                        id: aecSwitch
                        objectName: "inspectorAecEnabledSwitch"
                        text: ""
                        on: !!panel.v130 && panel.v130.aecEnabled
                        Accessible.name: "Echo cancellation (AEC3)"
                        Accessible.description: "For desk speakers or leaky open-back headphones."
                        onRequested: if (panel.v130) panel.v130.setAecEnabled(!panel.v130.aecEnabled)
                        Layout.alignment: Qt.AlignVCenter
                    }
                }
                Caption {
                    text: "For desk speakers or leaky open-back headphones."
                    color: Look.t.text_muted
                    font.pixelSize: Look.fsBody
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                    Accessible.ignored: true
                }
            }
            ColumnLayout {
                id: aecDetailBlock
                visible: !!panel.v130 && panel.v130.aecEnabled
                spacing: 10
                Layout.fillWidth: true
                onVisibleChanged: if (visible) aecFade.restart()
                FadeIn on opacity { id: aecFade }
                StatusText {
                    objectName: "inspectorAecEvidenceText"
                    text: {
                        if (!panel.v130)
                            return ""
                        const raw = panel.v130.aecEvidenceText
                        return panel.v130.aecActive ? raw.replace(/^Active\s*\u00b7\s*/i, "") : raw
                    }
                    font.pixelSize: Look.fsBody
                    font.weight: Font.Medium
                    font.features: { "tnum": 1 }
                    color: panel.v130 && panel.v130.aecActive ? Look.t.status_ok_text : Look.t.text_muted
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                ColumnLayout {
                    spacing: 4
                    Layout.fillWidth: true
                    Caption {
                        text: "Cancellation strength"
                        font.pixelSize: Look.fsBody
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        implicitWidth: aecModeRow.implicitWidth + 6
                        implicitHeight: 32
                        radius: Look.t.radiusControl + 3
                        color: Look.t.data_surface
                        border.color: Look.t.border_strong
                        Accessible.role: Accessible.Grouping
                        Accessible.name: "AEC cancellation strength"
                        RowLayout {
                            id: aecModeRow
                            anchors.fill: parent
                            anchors.margins: 3
                            spacing: 2
                            Repeater {
                                model: [
                                    { key: "conservative", label: "Gentle" },
                                    { key: "moderate", label: "Moderate" },
                                    { key: "aggressive", label: "Strong" }
                                ]
                                delegate: InspectorModeChoice {
                                    required property var modelData
                                    objectName: "inspectorAecMode_" + modelData.key
                                    text: modelData.label
                                    current: !!panel.v130 && panel.v130.aecSuppressionMode === modelData.key
                                    Layout.fillWidth: true
                                    Layout.preferredWidth: 1
                                    Accessible.name: "AEC cancellation strength " + modelData.label
                                    onClicked: if (panel.v130) panel.v130.setAecSuppressionMode(modelData.key)
                                }
                            }
                        }
                    }
                }
                ColumnLayout {
                    spacing: 2
                    Layout.fillWidth: true
                    InspectorV130Fader {
                        faderName: "inspectorAecDelayFader"
                        label: "Echo delay"
                        readout: panel.v130
                                 ? (panel.v130.aecFixedDelayMs <= 0.1
                                    ? "Auto · adaptive" : "Manual · " + Math.round(panel.v130.aecFixedDelayMs) + " ms")
                                 : "Auto · adaptive"
                        proxy: panel.v130 ? panel.v130.aecFixedDelayProxy : null
                        snap: 1
                    }
                    // Geometrically calibrated tick scale locked 1:1 to Fader's 16px handle travel (0..500 ms).
                    Item {
                        id: aecDelayScale
                        objectName: "inspectorAecDelayScale"
                        Layout.fillWidth: true
                        implicitHeight: 22
                        readonly property real handleHalf: 8
                        readonly property real travel: Math.max(0, width - 2 * handleHalf)
                        readonly property bool isAuto: !panel.v130 || panel.v130.aecFixedDelayMs <= 0.1
                        Accessible.ignored: true
                        Repeater {
                            model: [
                                { label: "Auto",   frac: 0.00, align: "left",   autoTag: true  },
                                { label: "125",    frac: 0.25, align: "center", autoTag: false },
                                { label: "250",    frac: 0.50, align: "center", autoTag: false },
                                { label: "375",    frac: 0.75, align: "center", autoTag: false },
                                { label: "500 ms", frac: 1.00, align: "right",  autoTag: false }
                            ]
                            delegate: Item {
                                id: delayTick
                                required property var modelData
                                readonly property real tickX: aecDelayScale.handleHalf
                                    + modelData.frac * aecDelayScale.travel
                                x: 0
                                y: 0
                                width: aecDelayScale.width
                                height: aecDelayScale.height
                                Accessible.ignored: true
                                Rectangle {
                                    x: Math.round(delayTick.tickX)
                                    y: 0
                                    width: 1
                                    height: delayTick.modelData.autoTag ? 5 : 4
                                    color: delayTick.modelData.autoTag && aecDelayScale.isAuto
                                           ? Look.t.accent_text : Look.t.control_edge
                                }
                                Text {
                                    id: delayTickLabel
                                    x: delayTick.modelData.align === "left" ? 0
                                     : delayTick.modelData.align === "right"
                                       ? Math.max(0, aecDelayScale.width - implicitWidth)
                                     : Math.max(0, Math.min(aecDelayScale.width - implicitWidth,
                                                            Math.round(delayTick.tickX - implicitWidth / 2)))
                                    y: 6
                                    textFormat: Text.PlainText
                                    text: delayTick.modelData.label
                                    color: delayTick.modelData.autoTag && aecDelayScale.isAuto
                                           ? Look.t.accent_text : Look.t.text_muted
                                    font.pixelSize: Look.fsCaption
                                    font.weight: delayTick.modelData.autoTag && aecDelayScale.isAuto
                                                 ? Font.DemiBold : Font.Medium
                                    font.features: { "tnum": 1 }
                                }
                            }
                        }
                    }
                    Caption {
                        text: "Drag right for fixed manual delay"
                        color: Look.t.text_muted
                        font.pixelSize: Look.fsBody
                        Layout.topMargin: 2
                        Layout.fillWidth: true
                        Accessible.ignored: true
                    }
                }
            }
        }
            }
        }
        // Studio telemetry summary for Input cleanup so the drawer stays informative even with AEC off.
        Loader {
            id: cleanupDetailsLoader
            active: panel.card.key === "cleanup"
            visible: active
            Layout.fillWidth: true
            Layout.topMargin: 6
            sourceComponent: Component {
        Rectangle {
            id: cleanupDetailsCard
            objectName: "inspectorCleanupDetails"
            width: cleanupDetailsLoader.width
            color: Look.t.highContrast ? Look.t.data_surface : Qt.alpha(Look.t.data_surface, 0.45)
            border.color: Look.t.highContrast ? Look.t.control_edge : Look.t.panel_edge
            radius: Look.t.radiusControl
            implicitHeight: cleanupDetailsCol.implicitHeight + 28
            Layout.fillWidth: true
            Layout.topMargin: 6
            Accessible.role: Accessible.Grouping
            Accessible.name: "Input cleanup stage details"
            function rowValueText(labelName: string): string {
                const rows = panel.card && panel.card.rows ? panel.card.rows : []
                for (let i = 0; i < rows.length; ++i) {
                    const row = rows[i]
                    if (row.label === labelName && row.proxy) {
                        if (row.proxy.text !== undefined && row.proxy.text !== "")
                            return String(row.proxy.text)
                        if (row.proxy.items && row.proxy.index >= 0 && row.proxy.index < row.proxy.items.length)
                            return String(row.proxy.items[row.proxy.index])
                    }
                }
                return ""
            }
            readonly property string cleanupSpec: {
                const mode = rowValueText("Cleanup").toLowerCase()
                if (mode === "gentle") return "Fixed 80 Hz high-pass · Adaptive rumble & hum notch (up to 100 Hz)"
                if (mode === "strong") return "Fixed 80 Hz high-pass · Adaptive rumble & dual hum notch (up to 120 Hz)"
                return "Fixed 80 Hz high-pass · Adaptive cleanup off"
            }
            readonly property string inputModeSpec: {
                const raw = rowValueText("Input mode")
                const key = raw.toLowerCase()
                if (key.indexOf("phase") >= 0) return "Phase-safe mono · aligns stereo before summing"
                if (key === "average") return "Average · equal L+R stereo sum to mono"
                if (key === "left") return "Left · uses left channel only"
                if (key === "right") return "Right · uses right channel only"
                if (key.indexOf("rms") >= 0) return "Max RMS · tracks the louder stereo channel"
                return raw !== "" ? raw : "Phase-safe mono · aligns stereo before summing"
            }
            readonly property string echoRefSpec: {
                if (!panel.v130 || !panel.v130.aecEnabled) return "Echo cancellation off"
                if (panel.v130.aecReferenceDevice !== "") return panel.v130.aecReferenceDevice
                return "System speaker loopback · waiting for output"
            }
            ColumnLayout {
                id: cleanupDetailsCol
                anchors.fill: parent
                anchors.margins: 14
                spacing: 10
                SectionLabel {
                    text: "Stage details"
                    font.pixelSize: Look.fsLead
                    color: Look.t.text_primary
                    Accessible.role: Accessible.Heading
                    Accessible.name: text
                }
                ColumnLayout {
                    spacing: 2
                    Layout.fillWidth: true
                    Caption {
                        text: "Active filter"
                        font.pixelSize: Look.fsCaption
                        font.weight: Font.DemiBold
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: cleanupDetailsCard.cleanupSpec
                        color: Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
                Rectangle {
                    implicitHeight: 1
                    color: Look.t.glass_edge
                    Layout.fillWidth: true
                }
                ColumnLayout {
                    spacing: 2
                    Layout.fillWidth: true
                    Caption {
                        text: "Input mode"
                        font.pixelSize: Look.fsCaption
                        font.weight: Font.DemiBold
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: cleanupDetailsCard.inputModeSpec
                        color: Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
                Rectangle {
                    implicitHeight: 1
                    color: Look.t.glass_edge
                    Layout.fillWidth: true
                }
                ColumnLayout {
                    spacing: 2
                    Layout.fillWidth: true
                    Caption {
                        text: "Echo reference"
                        font.pixelSize: Look.fsCaption
                        font.weight: Font.DemiBold
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: cleanupDetailsCard.echoRefSpec
                        color: panel.v130 && panel.v130.aecEnabled ? Look.t.text_primary : Look.t.text_muted
                        font.pixelSize: Look.fsBody
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
            }
        }
            }
        }
        // Voice protection & DeepFilter controls surfaced directly inside Noise suppression.
        Loader {
            id: vgSectionLoader
            active: panel.card.key === "suppression" && panel.v130 !== null
            visible: active
            Layout.fillWidth: true
            Layout.topMargin: 4
            sourceComponent: Component {
        ColumnLayout {
            id: vgSection
            objectName: "inspectorVoiceGuardSection"
            readonly property bool dfBackendActive: {
                const rows = panel.card && panel.card.rows ? panel.card.rows : []
                for (let i = 0; i < rows.length; ++i) {
                    const row = rows[i]
                    if (row.kind === "combo" && row.proxy) {
                        const raw = row.proxy.text !== undefined && row.proxy.text !== ""
                                    ? row.proxy.text
                                    : (row.proxy.items && row.proxy.index >= 0
                                       ? row.proxy.items[row.proxy.index] : "")
                        return String(raw).toLowerCase().indexOf("deepfilter") >= 0
                    }
                }
                return false
            }
            readonly property int effectiveActiveCount: !panel.v130 ? 0
                : (panel.v130.vgClickDuckingEnabled ? 1 : 0)
                + (panel.v130.vgPopGuardEnabled ? 1 : 0)
                + (panel.v130.vgSpeechProtectionEnabled ? 1 : 0)
                + (vgSection.dfBackendActive
                   ? (panel.v130.dfVoiceHoldEnabled ? 1 : 0)
                     + (panel.v130.dfAdaptiveLadderEnabled ? 1 : 0)
                   : 0)
            readonly property int standbyDfCount: !panel.v130 || vgSection.dfBackendActive ? 0
                : (panel.v130.dfVoiceHoldEnabled ? 1 : 0)
                + (panel.v130.dfAdaptiveLadderEnabled ? 1 : 0)
            readonly property int totalEnabledCount: vgSection.effectiveActiveCount + vgSection.standbyDfCount
            readonly property bool anyGuardOn: !!panel.v130 && (
                panel.v130.vgClickDuckingEnabled
                || panel.v130.vgPopGuardEnabled
                || panel.v130.vgSpeechProtectionEnabled)
            width: vgSectionLoader.width
            spacing: 8
            Layout.fillWidth: true
            Layout.topMargin: 4
            Rectangle {
                implicitHeight: 1
                color: Look.t.glass_edge
                Layout.fillWidth: true
                Layout.bottomMargin: 2
            }
            RowLayout {
                spacing: 8
                Layout.fillWidth: true
                Layout.bottomMargin: 4
                SectionLabel {
                    text: "Voice protection"
                    font.pixelSize: Look.fsLead
                    color: Look.t.text_primary
                    Layout.fillWidth: true
                    Accessible.role: Accessible.Heading
                    Accessible.name: text
                }
                InspectorStatusPill {
                    objectName: "inspectorVgStatusPill"
                    state: vgSection.effectiveActiveCount === 0 ? "idle"
                         : vgSection.dfBackendActive && panel.v130 && panel.v130.dfAdaptiveStepdowns > 0 ? "warn"
                         : "ok"
                    text: vgSection.effectiveActiveCount === 0 ? "Off"
                        : vgSection.effectiveActiveCount + " active"
                }
            }
            InspectorV130Switch {
                switchName: "inspectorVgClickSwitch"
                label: "Click ducking"
                note: "Softens sharp keyboard and mouse clicks."
                checkedState: !!panel.v130 && panel.v130.vgClickDuckingEnabled
                onToggleRequested: if (panel.v130) panel.v130.setVgClickDuckingEnabled(!panel.v130.vgClickDuckingEnabled)
            }
            InspectorV130Switch {
                switchName: "inspectorVgPopSwitch"
                label: "Pop guard"
                note: "Raises high-pass briefly on mic plosives."
                checkedState: !!panel.v130 && panel.v130.vgPopGuardEnabled
                onToggleRequested: if (panel.v130) panel.v130.setVgPopGuardEnabled(!panel.v130.vgPopGuardEnabled)
            }
            InspectorV130Switch {
                switchName: "inspectorVgSpeechSwitch"
                label: "Speech protection"
                note: "Blends dry voice back past your ceiling."
                checkedState: !!panel.v130 && panel.v130.vgSpeechProtectionEnabled
                onToggleRequested: if (panel.v130) panel.v130.setVgSpeechProtectionEnabled(!panel.v130.vgSpeechProtectionEnabled)
            }
            Rectangle {
                visible: vgSection.dfBackendActive
                implicitHeight: 1
                color: Look.t.glass_edge
                Layout.fillWidth: true
                Layout.topMargin: 2
            }
            Caption {
                visible: vgSection.dfBackendActive
                text: "DeepFilter"
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            Disclosure {
                id: dfOptionsDisclosure
                objectName: "inspectorDfOptionsDisclosure"
                m: panel.m
                visible: !vgSection.dfBackendActive
                text: vgSection.standbyDfCount > 0
                      ? "DeepFilter options (" + vgSection.standbyDfCount + " saved)"
                      : "DeepFilter options"
                subject: "DeepFilter"
                Layout.fillWidth: true
                Layout.topMargin: 2
            }
            Caption {
                objectName: "inspectorDfInactiveCaption"
                visible: !vgSection.dfBackendActive && !dfOptionsDisclosure.open
                text: "Inactive while RNNoise is selected."
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Layout.topMargin: -4
                Accessible.ignored: true
            }
            ColumnLayout {
                visible: vgSection.dfBackendActive || dfOptionsDisclosure.open
                spacing: 8
                Layout.fillWidth: true
                Repeater {
                    model: !vgSection.dfBackendActive
                        ? panel.card.rows.filter(row => String(row.label || "").indexOf("Attenuation") === 0)
                        : []
                    delegate: ControlRow {
                        required property var modelData
                        m: panel.m
                        row: modelData
                        Layout.fillWidth: true
                    }
                }
                InspectorV130Switch {
                    switchName: "inspectorDfVoiceHoldSwitch"
                    label: "DeepFilter Voice Hold"
                    note: "Keeps quiet trailing syllables intact."
                    dimmedControl: !vgSection.dfBackendActive
                    stateTag: !vgSection.dfBackendActive && !!panel.v130 && panel.v130.dfVoiceHoldEnabled ? "Saved on" : ""
                    checkedState: !!panel.v130 && panel.v130.dfVoiceHoldEnabled
                    onToggleRequested: if (panel.v130) panel.v130.setDfVoiceHoldEnabled(!panel.v130.dfVoiceHoldEnabled)
                }
                InspectorV130Switch {
                    switchName: "inspectorDfAdaptiveLadderSwitch"
                    label: "Adaptive CPU ladder"
                    note: "Steps down model tier on CPU spikes."
                    dimmedControl: !vgSection.dfBackendActive
                    stateTag: !vgSection.dfBackendActive && !!panel.v130 && panel.v130.dfAdaptiveLadderEnabled ? "Saved on" : ""
                    checkedState: !!panel.v130 && panel.v130.dfAdaptiveLadderEnabled
                    onToggleRequested: if (panel.v130) panel.v130.setDfAdaptiveLadderEnabled(!panel.v130.dfAdaptiveLadderEnabled)
                }
            }
            StatusText {
                objectName: "inspectorVgEvidenceText"
                visible: vgSection.dfBackendActive && vgSection.totalEnabledCount > 0
                text: !panel.v130 ? ""
                    : panel.v130.dfEvidenceText + "\n" + panel.v130.vgEvidenceText
                font.pixelSize: Look.fsBody
                font.features: { "tnum": 1 }
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Layout.topMargin: 2
            }
            Disclosure {
                id: vgTuning
                objectName: "inspectorVgTuningDisclosure"
                m: panel.m
                text: "Protection tuning"
                subject: "Voice protection"
                visible: vgSection.anyGuardOn
                Layout.fillWidth: true
                Layout.topMargin: 4
            }
            ColumnLayout {
                visible: vgSection.anyGuardOn && vgTuning.open
                spacing: 10
                Layout.fillWidth: true
                onVisibleChanged: if (visible) vgTuningFade.restart()
                FadeIn on opacity { id: vgTuningFade }
                InspectorV130Fader {
                    faderName: "inspectorVgClickMaxFader"
                    label: "Click ducking limit"
                    readout: panel.v130
                             ? panel.v130.vgClickMaxAttenuationDb.toFixed(1) + " dB" : "12.0 dB"
                    proxy: panel.v130 ? panel.v130.vgClickMaxProxy : null
                    snap: 0.5
                }
                InspectorV130Fader {
                    faderName: "inspectorVgPopMaxFader"
                    label: "Pop guard high-pass limit"
                    readout: panel.v130
                             ? Math.round(panel.v130.vgPopMaxHpfHz) + " Hz" : "150 Hz"
                    proxy: panel.v130 ? panel.v130.vgPopMaxProxy : null
                    snap: 5
                }
                InspectorV130Fader {
                    faderName: "inspectorVgMaxSpeechFader"
                    label: "Speech protection ceiling"
                    readout: panel.v130
                             ? panel.v130.vgMaxSpeechAttenuationDb.toFixed(1) + " dB" : "15.0 dB"
                    proxy: panel.v130 ? panel.v130.vgMaxSpeechProxy : null
                    snap: 0.5
                }
            }
        }
            }
        }
            BodyText {
                text: (panel.card.help || "").replace(" Packaged builds use bundled, integrity-checked model files.", "")
                visible: text !== ""
                color: Look.t.text_muted
                font.pixelSize: Look.fsBody
                Layout.topMargin: 4
                Layout.bottomMargin: 10
            }
        }
        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.rightMargin: 18
            anchors.bottom: parent.bottom
            height: 14
            z: 2
            visible: inspectorScrollPage.contentHeight > inspectorScrollPage.height
                     && inspectorScrollPage.contentY < inspectorScrollPage.contentHeight - inspectorScrollPage.height - 2
                     && !Look.t.highContrast
            gradient: Gradient {
                GradientStop { position: 0; color: Qt.alpha(panel.surface, 0) }
                GradientStop { position: 1; color: panel.surface }
            }
            Accessible.ignored: true
        }
    }
    Rectangle {
        implicitHeight: 1
        color: Look.t.glass_edge
        Layout.fillWidth: true
    }
    Item {
        objectName: "inspectorFooterHint"
        implicitHeight: 38
        Layout.fillWidth: true
        Accessible.ignored: true
        Caption {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.leftMargin: 18
            anchors.rightMargin: 18
            anchors.verticalCenter: parent.verticalCenter
            text: "Tab to move between controls · Esc to close"
            color: Look.t.text_muted
            font.pixelSize: Look.fsCaption
            elide: Text.ElideRight
            Accessible.ignored: true
        }
    }
}
