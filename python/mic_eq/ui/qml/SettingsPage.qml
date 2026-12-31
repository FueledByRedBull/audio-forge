// Settings page: fixed non-scrolling header over a clipped scrolling two-column card grid.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Templates as T

ColumnLayout {
    id: settingsPage
    objectName: "settingsPage"
    spacing: 0
    // The shared model.
    required property var m
    // Forward scroll & edge properties so Main.qml and viewport callers talk directly to settingsScroll.
    property alias topEdgeColor: settingsScroll.topEdgeColor
    property alias bottomEdgeColor: settingsScroll.bottomEdgeColor
    property alias contentY: settingsScroll.contentY
    property alias contentHeight: settingsScroll.contentHeight
    readonly property real maxY: settingsScroll.maxY
    property alias leftInset: settingsScroll.leftInset
    property alias rightInset: settingsScroll.rightInset
    function scrollTo(y) { settingsScroll.scrollTo(y) }
    // Cap card width on wide windows so labels stay close to their switches and chevrons.
    readonly property int cardMaxWidth: 760
    readonly property bool twoCol: width >= 1060
    readonly property real gridAvail: Math.max(0, Math.min(1360, width - leftInset - rightInset) - 16)
    readonly property bool muteShortcutEnabled: {
        const cards = settingsPage.m && settingsPage.m.settings && settingsPage.m.settings.cards
                      ? settingsPage.m.settings.cards : []
        for (let i = 0; i < cards.length; ++i) {
            const rows = cards[i].rows || []
            for (let j = 0; j < rows.length; ++j) {
                const p = rows[j].proxy
                if (p && p.text && p.text.indexOf("Enable global mute shortcut") >= 0)
                    return !!p.checked
            }
        }
        return true
    }
    readonly property bool dfBackendActive: {
        const stages = settingsPage.m && settingsPage.m.stages ? settingsPage.m.stages : []
        for (let i = 0; i < stages.length; ++i) {
            if (stages[i].key === "suppression") {
                const rows = stages[i].rows || []
                for (let j = 0; j < rows.length; ++j) {
                    const row = rows[j]
                    if (row.kind === "combo" && row.proxy) {
                        const raw = row.proxy.text !== undefined && row.proxy.text !== ""
                                    ? row.proxy.text
                                    : (row.proxy.items && row.proxy.index >= 0
                                       ? row.proxy.items[row.proxy.index] : "")
                        return String(raw).toLowerCase().indexOf("deepfilter") >= 0
                    }
                }
            }
        }
        return false
    }
    readonly property var leftCards: {
        const cards = settingsPage.m && settingsPage.m.settings && settingsPage.m.settings.cards
                      ? settingsPage.m.settings.cards : []
        if (!settingsPage.twoCol)
            return cards
        return cards.filter(c => String(c.title || "").toLowerCase() !== "help")
    }
    readonly property var rightCards: {
        const cards = settingsPage.m && settingsPage.m.settings && settingsPage.m.settings.cards
                      ? settingsPage.m.settings.cards : []
        if (!settingsPage.twoCol)
            return []
        return cards.filter(c => String(c.title || "").toLowerCase() === "help")
    }
    function jumpToItem(targetItem) {
        if (!targetItem)
            return
        const pos = targetItem.mapToItem(settingsScroll.contentItem, 0, 0).y
        settingsScroll.scrollTo(Math.max(0, pos - 8))
    }
    function isMuteShortcutChild(row): bool {
        if (!row)
            return false
        if (row.kind === "hotkey")
            return true
        const txt = row.proxy && row.proxy.text ? String(row.proxy.text) : ""
        return txt.indexOf("Global mute shortcut mode") === 0
            || txt.indexOf("Reset mute shortcut") === 0
    }

    // Subtle 1px divider separating logical setting groups inside a card.
    component Hairline: Rectangle {
        implicitHeight: 1
        color: Look.t.highContrast ? Look.t.border : Look.t.panel_edge
        Layout.fillWidth: true
        Layout.leftMargin: 10
        Layout.rightMargin: 10
    }

    // The line that records the global mute shortcut: pressed, it takes the next key combination.
    // Esc, moving focus away or the page closing cancels. A combination the shortcut cannot use
    // keeps it recording and says why; one the desktop refuses ends it with the reason.
    component HotkeyRow: T.AbstractButton {
        id: field
        required property var p
        property bool dimControl: false
        property real indent: 0
        readonly property bool capturing: p.capturing
        implicitHeight: Math.max(38, lines.implicitHeight + 12)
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
            anchors.fill: parent
            anchors.leftMargin: field.indent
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
                    color: field.dimControl ? Look.t.text_muted : Look.t.text_primary
                    font.pixelSize: Look.fsBody
                    elide: Text.ElideRight
                    leftPadding: 10 + field.indent
                    Layout.fillWidth: true
                }
                Rectangle {
                    implicitWidth: keys.implicitWidth + 20
                    implicitHeight: keys.implicitHeight + 10
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.width: field.capturing ? 2 : 1
                    border.color: field.capturing ? Look.t.accent
                                : field.dimControl ? Look.t.border_strong
                                : Look.t.control_edge
                    opacity: field.dimControl ? 0.72 : 1.0
                    Behavior on opacity { NumberAnimation { duration: Look.t.motionRow } }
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
                leftPadding: 10 + field.indent
                rightPadding: 10
                Layout.fillWidth: true
            }
        }
    }

    // Reusable v1.30 switch row with label + subtitle on the left and SwitchButton on the right.
    component V130SwitchRow: RowLayout {
        id: swRow
        property string label: ""
        property string note: ""
        property string badge: ""
        property string switchName: ""
        property bool checkedState: false
        property bool controlEnabled: true
        property bool dimSwitch: false
        signal toggleRequested(bool nextValue)
        spacing: 12
        Layout.fillWidth: true
        Layout.leftMargin: 10
        Layout.rightMargin: 10
        ColumnLayout {
            spacing: 2
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignVCenter
            Flow {
                spacing: 6
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: swRow.label
                    color: !swRow.controlEnabled ? Look.t.action_disabled_text
                         : swRow.dimSwitch ? Look.t.text_muted : Look.t.text_primary
                    font.pixelSize: Look.fsBody + 1
                    font.weight: Font.Medium
                    wrapMode: Text.Wrap
                    Accessible.ignored: true
                }
                Rectangle {
                    visible: swRow.badge !== ""
                    implicitWidth: swBadgeText.implicitWidth + 10
                    implicitHeight: swBadgeText.implicitHeight + 4
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.color: Look.t.border_strong
                    Accessible.ignored: true
                    Text {
                        id: swBadgeText
                        anchors.centerIn: parent
                        textFormat: Text.PlainText
                        text: swRow.badge
                        color: Look.t.text_muted
                        font.pixelSize: Look.fsCaption
                        Accessible.ignored: true
                    }
                }
            }
            Caption {
                visible: swRow.note !== ""
                text: swRow.note
                font.pixelSize: Look.fsBody
                wrapMode: Text.Wrap
                Layout.fillWidth: true
                Accessible.ignored: true
            }
        }
        SwitchButton {
            objectName: swRow.switchName
            text: ""
            on: swRow.checkedState
            enabled: swRow.controlEnabled
            live: swRow.controlEnabled
            opacity: swRow.dimSwitch ? 0.55 : 1.0
            Accessible.name: swRow.label + (swRow.badge !== "" ? " (" + swRow.badge + ")" : "")
            Accessible.description: swRow.note
            onRequested: swRow.toggleRequested(!swRow.checkedState)
            Layout.alignment: Qt.AlignVCenter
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
                font.pixelSize: Look.fsBody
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

    // Compact segmented choice button inside a concentric pill well (matching EqualizerPage's Show control).
    component V130ChoiceBtn: KeyButton {
        id: choiceBtn
        property bool selected: false
        implicitHeight: 26
        implicitWidth: choiceLabel.implicitWidth + 22
        focusPolicy: Qt.StrongFocus
        Accessible.role: Accessible.RadioButton
        Accessible.name: text
        Accessible.checkable: true
        Accessible.checked: selected
        Accessible.onToggleAction: click()
        background: Rectangle {
            radius: Look.t.radiusControl
            color: choiceBtn.pressed ? Look.t.control_pressed
                 : choiceBtn.selected ? Look.t.control_pressed
                 : choiceBtn.hovered ? Look.t.control_surface_alt : "transparent"
            border.width: choiceBtn.selected ? 1 : 0
            border.color: !choiceBtn.selected ? "transparent"
                        : Look.t.highContrast ? Look.t.hover_text : Look.t.control_edge
            scale: choiceBtn.pressed && !Look.reducedMotion ? Look.t.pressScale : 1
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
                x: Math.max(4, parent.radius)
                y: 1
                width: Math.max(0, parent.width - 2 * x)
                height: 1
                color: Look.t.card_highlight
                opacity: 0.55
                visible: choiceBtn.selected && !Look.t.highContrast
            }
            Rectangle {
                objectName: "hcPressOutline"
                anchors.fill: parent
                anchors.margins: 2
                radius: Math.max(0, parent.radius - 2)
                color: "transparent"
                border.width: 2
                border.color: Look.t.hover_text
                visible: choiceBtn.pressed && Look.t.highContrast
            }
            FocusRing { control: choiceBtn; outset: 0 }
        }
        contentItem: Text {
            id: choiceLabel
            text: choiceBtn.text
            textFormat: Text.PlainText
            color: choiceBtn.selected ? Look.t.hover_text
                 : choiceBtn.hovered ? Look.t.text_primary : Look.t.text_muted
            font.pixelSize: Look.fsBody
            font.weight: choiceBtn.selected ? Font.DemiBold : Font.Normal
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
        }
    }

    // Reusable menu-backed settings card placed in Left column or balanced Right column.
    component SettingsMenuCard: Surface {
        id: menuCard
        required property var modelData
        objectName: "settingsCard_" + modelData.title.toLowerCase().replace(/\s+/g, "_")
        spacing: 2
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth
        function hasVisibleBefore(rows, idx: int): bool {
            for (let i = 0; i < idx; ++i) {
                if (rows[i] && rows[i].proxy && rows[i].proxy.shown)
                    return true
            }
            return false
        }
        Title {
            text: {
                const lower = String(menuCard.modelData.title || "").toLowerCase()
                if (lower === "options")
                    return "Routing & capture"
                if (lower === "tray and background")
                    return "Tray & background"
                return menuCard.modelData.title
            }
            bottomPadding: 10
        }
        Repeater {
            model: menuCard.modelData.rows
            delegate: ColumnLayout {
                id: lineWrap
                required property var modelData
                required property int index
                readonly property bool isMuteChild: settingsPage.isMuteShortcutChild(modelData)
                readonly property bool dimControl: isMuteChild && !settingsPage.muteShortcutEnabled
                readonly property bool isAttachedNote: !modelData.proxy.enabled
                                                       && modelData.kind === "action"
                                                       && modelData.proxy.text !== ""
                visible: modelData.proxy.shown
                spacing: 0
                Layout.fillWidth: true
                Layout.topMargin: isAttachedNote ? -4 : 0
                Hairline {
                    visible: !lineWrap.isAttachedNote && menuCard.hasVisibleBefore(menuCard.modelData.rows, lineWrap.index)
                    Layout.leftMargin: lineWrap.isMuteChild ? 24 : 10
                    Layout.topMargin: 2
                    Layout.bottomMargin: 2
                }
                Item {
                    id: lineSlot
                    Layout.fillWidth: true
                    implicitHeight: line.implicitHeight
                    // Continuous 2px guide bar linking dependent mute-shortcut controls to their parent toggle.
                    Rectangle {
                        visible: lineWrap.isMuteChild
                        x: 6
                        y: -2
                        width: 2
                        height: parent.height + 4
                        radius: 1
                        color: settingsPage.muteShortcutEnabled ? Look.t.accent_edge : Look.t.border_strong
                        Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
                        Accessible.ignored: true
                    }
                    Loader {
                        id: line
                        anchors.left: parent.left
                        anchors.right: parent.right
                        sourceComponent: lineWrap.modelData.kind === "hotkey" ? hotkeyLine : settingLine
                        Component {
                            id: settingLine
                            SettingRow {
                                id: sRow
                                m: settingsPage.m
                                row: lineWrap.modelData
                                indent: lineWrap.isMuteChild ? 14 : 0
                                readonly property bool dimControl: lineWrap.dimControl
                                readonly property bool isSplitMenu: lineWrap.modelData.kind === "menu"
                                                                    && p.text.indexOf(": ") > 0
                                readonly property string menuLabel: isSplitMenu
                                                                    ? p.text.slice(0, p.text.indexOf(": "))
                                                                    : p.text
                                readonly property string menuValue: isSplitMenu
                                                                    ? p.text.slice(p.text.indexOf(": ") + 2)
                                                                    : ""
                                readonly property bool isResetAction: lineWrap.modelData.kind === "action"
                                                                      && p.text.indexOf("Reset mute shortcut") === 0
                                readonly property bool isMuteToggleParent: isSwitch
                                                                           && p.text.indexOf("Enable global mute shortcut (") === 0
                                readonly property bool isDisabledNote: !p.enabled
                                                                       && lineWrap.modelData.kind === "action"
                                                                       && p.text !== ""
                                readonly property bool isDisabledSwitch: isSwitch && !p.enabled
                                implicitHeight: isDisabledNote
                                                ? Math.max(22, (contentItem ? contentItem.implicitHeight : 16) + 6)
                                                : isDisabledSwitch
                                                  ? Math.max(42, (contentItem ? contentItem.implicitHeight : 34) + 10)
                                                  : lineWrap.isMuteChild ? 38 : 42
                                function syncContent() {
                                    if (sRow.isSplitMenu && (!sRow.contentItem || sRow.contentItem.objectName !== "splitMenuContent"))
                                        sRow.contentItem = splitMenuContent.createObject(sRow)
                                    else if (sRow.isResetAction && (!sRow.contentItem || sRow.contentItem.objectName !== "resetActionContent"))
                                        sRow.contentItem = resetActionContent.createObject(sRow)
                                    else if (sRow.isDisabledNote && (!sRow.contentItem || sRow.contentItem.objectName !== "readableNoteContent"))
                                        sRow.contentItem = noteContent.createObject(sRow)
                                    else if (sRow.isDisabledSwitch && (!sRow.contentItem || sRow.contentItem.objectName !== "readableSwitchContent"))
                                        sRow.contentItem = readableSwitchContent.createObject(sRow)
                                    else if (sRow.isMuteToggleParent && (!sRow.contentItem || sRow.contentItem.objectName !== "muteToggleParentContent"))
                                        sRow.contentItem = muteToggleParentContent.createObject(sRow)
                                }
                                Component.onCompleted: sRow.syncContent()
                                Connections {
                                    target: sRow.p
                                    function onChanged() { sRow.syncContent() }
                                }
                                Component {
                                    id: splitMenuContent
                                    RowLayout {
                                        objectName: "splitMenuContent"
                                        spacing: 12
                                        Text {
                                            textFormat: Text.PlainText
                                            text: sRow.menuLabel
                                            color: (!sRow.enabled || sRow.dimControl) ? Look.t.text_muted
                                                 : sRow.pressed && Look.t.highContrast ? Look.t.hover_text : Look.t.text_primary
                                            font.pixelSize: Look.fsBody
                                            elide: Text.ElideRight
                                            leftPadding: 10 + sRow.indent
                                            Layout.fillWidth: true
                                            Accessible.ignored: true
                                        }
                                        Rectangle {
                                            implicitWidth: 210
                                            Layout.preferredWidth: Math.min(210, Math.max(160, Math.floor(sRow.width * 0.45)))
                                            implicitHeight: 30
                                            radius: Look.t.radiusControl
                                            color: Look.t.control_surface
                                            border.color: sRow.dimControl ? Look.t.border_strong : Look.t.control_edge
                                            opacity: sRow.dimControl ? 0.72 : 1.0
                                            Behavior on opacity { NumberAnimation { duration: Look.t.motionRow } }
                                            Layout.rightMargin: 10
                                            Accessible.ignored: true
                                            Rectangle {
                                                x: Math.max(4, parent.radius)
                                                y: 1
                                                width: Math.max(0, parent.width - 2 * x)
                                                height: 1
                                                color: Look.t.card_highlight
                                                visible: sRow.enabled && !Look.t.highContrast
                                            }
                                            RowLayout {
                                                anchors.fill: parent
                                                anchors.leftMargin: 10
                                                anchors.rightMargin: 10
                                                spacing: 8
                                                Text {
                                                    id: valText
                                                    textFormat: Text.PlainText
                                                    text: sRow.menuValue
                                                    color: sRow.enabled ? Look.t.text_primary : Look.t.text_muted
                                                    font.pixelSize: Look.fsBody
                                                    elide: Text.ElideRight
                                                    Layout.fillWidth: true
                                                    Accessible.ignored: true
                                                }
                                                Chevron {
                                                    m: settingsPage.m
                                                    visible: sRow.enabled && Look.hasIcons
                                                    color: sRow.pressed && Look.t.highContrast ? Look.t.hover_text
                                                         : sRow.hovered ? Look.t.text_primary
                                                         : Look.t.text_muted
                                                    text: settingsPage.m.glyphs.expand
                                                    Layout.alignment: Qt.AlignVCenter
                                                    Accessible.ignored: true
                                                }
                                            }
                                        }
                                    }
                                }
                                Component {
                                    id: resetActionContent
                                    RowLayout {
                                        objectName: "resetActionContent"
                                        spacing: 12
                                        Text {
                                            textFormat: Text.PlainText
                                            text: "Reset mute shortcut to default"
                                            color: (!sRow.enabled || sRow.dimControl) ? Look.t.text_muted
                                                 : sRow.pressed && Look.t.highContrast ? Look.t.hover_text : Look.t.text_primary
                                            font.pixelSize: Look.fsBody
                                            elide: Text.ElideRight
                                            leftPadding: 10 + sRow.indent
                                            Layout.fillWidth: true
                                            Accessible.ignored: true
                                        }
                                        Rectangle {
                                            implicitWidth: resetBadgeText.implicitWidth + 20
                                            implicitHeight: Math.max(24, resetBadgeText.implicitHeight + 8)
                                            radius: Look.t.radiusControl
                                            color: Look.t.control_surface
                                            border.color: Look.t.border_strong
                                            opacity: sRow.dimControl ? 0.72 : 1.0
                                            Behavior on opacity { NumberAnimation { duration: Look.t.motionRow } }
                                            Layout.rightMargin: 10
                                            Accessible.ignored: true
                                            Text {
                                                id: resetBadgeText
                                                anchors.centerIn: parent
                                                textFormat: Text.PlainText
                                                text: "Reset"
                                                color: sRow.enabled ? Look.t.text_primary
                                                     : sRow.dimControl ? Look.t.text_muted
                                                     : Look.t.action_disabled_text
                                                font.pixelSize: Look.fsCaption
                                                Accessible.ignored: true
                                            }
                                        }
                                    }
                                }
                                Component {
                                    id: muteToggleParentContent
                                    RowLayout {
                                        objectName: "muteToggleParentContent"
                                        spacing: 12
                                        Text {
                                            textFormat: Text.PlainText
                                            text: "Enable global mute shortcut"
                                            color: !sRow.enabled ? Look.t.action_disabled_text
                                                 : sRow.pressed && Look.t.highContrast ? Look.t.hover_text : Look.t.text_primary
                                            font.pixelSize: Look.fsBody
                                            elide: Text.ElideRight
                                            leftPadding: 10 + sRow.indent
                                            Layout.fillWidth: true
                                            Accessible.ignored: true
                                        }
                                        Toggle {
                                            proxy: sRow.p
                                            enabled: false
                                            live: sRow.enabled
                                            activeFocusOnTab: false
                                            Accessible.ignored: true
                                            Layout.rightMargin: 10
                                        }
                                    }
                                }
                                Component {
                                    id: readableSwitchContent
                                    ColumnLayout {
                                        objectName: "readableSwitchContent"
                                        spacing: 2
                                        RowLayout {
                                            spacing: 12
                                            Layout.fillWidth: true
                                            Text {
                                                textFormat: Text.PlainText
                                                text: sRow.p.text
                                                color: sRow.enabled ? Look.t.text_primary : Look.t.text_muted
                                                font.pixelSize: Look.fsBody
                                                elide: Text.ElideRight
                                                leftPadding: 10 + sRow.indent
                                                Layout.fillWidth: true
                                                Accessible.ignored: true
                                            }
                                            Toggle {
                                                proxy: sRow.p
                                                enabled: false
                                                live: sRow.enabled
                                                opacity: sRow.enabled ? 1.0 : 0.55
                                                activeFocusOnTab: false
                                                Accessible.ignored: true
                                                Layout.rightMargin: 10
                                            }
                                        }
                                        Text {
                                            visible: !sRow.enabled && sRow.p.text.indexOf("Keep running in tray") === 0
                                            textFormat: Text.PlainText
                                            text: "System tray is unavailable in this desktop session"
                                            color: Look.t.text_muted
                                            font.pixelSize: Look.fsCaption
                                            wrapMode: Text.Wrap
                                            leftPadding: 10 + sRow.indent
                                            rightPadding: 10
                                            Layout.fillWidth: true
                                            Accessible.ignored: true
                                        }
                                    }
                                }
                                Component {
                                    id: noteContent
                                    RowLayout {
                                        objectName: "readableNoteContent"
                                        spacing: 8
                                        Text {
                                            textFormat: Text.PlainText
                                            text: sRow.p.text
                                            color: Look.t.text_muted
                                            font.pixelSize: Look.fsCaption
                                            wrapMode: Text.Wrap
                                            leftPadding: 10 + sRow.indent
                                            rightPadding: 10
                                            topPadding: 0
                                            bottomPadding: 4
                                            Layout.fillWidth: true
                                            Accessible.ignored: true
                                        }
                                    }
                                }
                            }
                        }
                        Component {
                            id: hotkeyLine
                            HotkeyRow {
                                p: lineWrap.modelData.proxy
                                dimControl: lineWrap.dimControl
                                indent: lineWrap.isMuteChild ? 14 : 0
                            }
                        }
                    }
                }
            }
        }
    }

    // Fixed non-scrolling page header with section jump navigation so context stays unmistakable
    // while scrolled; the clipped viewport below fades cards cleanly beneath the header rule.
    ColumnLayout {
        id: settingsHeaderCol
        Layout.fillWidth: true
        Layout.leftMargin: settingsPage.leftInset + 2
        Layout.rightMargin: settingsPage.rightInset
        Layout.topMargin: 2
        Layout.bottomMargin: 10
        spacing: 8
        RowLayout {
            spacing: 12
            Layout.fillWidth: true
            ColumnLayout {
                spacing: 2
                Layout.fillWidth: true
                Heading {
                    objectName: "settingsTitle"
                    text: "Settings"
                    font.weight: Font.DemiBold
                    Accessible.role: Accessible.Heading
                    Accessible.name: text
                }
                Caption {
                    text: "Configure audio routing, Direct APO transport, voice protection, and desktop automation."
                    font.pixelSize: Look.fsBody
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
            // Lightweight section jump pills that highlight the active scroll band and jump cleanly.
            Rectangle {
                id: settingsSectionBar
                objectName: "settingsSectionBar"
                visible: settingsPage.twoCol
                readonly property string activeSection: {
                    const y = settingsScroll.contentY
                    if (y < 220)
                        return "audio"
                    if (y < 520)
                        return "automation"
                    return "tray"
                }
                implicitWidth: sectionJumpRow.implicitWidth + 6
                implicitHeight: sectionJumpRow.implicitHeight + 6
                radius: Look.t.radiusControl + 3
                color: Look.t.data_surface
                border.color: Look.t.panel_edge
                Layout.alignment: Qt.AlignVCenter
                Accessible.role: Accessible.Grouping
                Accessible.name: "Settings sections"
                Row {
                    id: sectionJumpRow
                    x: 3
                    y: 3
                    spacing: 2
                    V130ChoiceBtn {
                        objectName: "settingsJumpAudio"
                        text: "Audio & transport"
                        selected: settingsSectionBar.activeSection === "audio"
                        Accessible.name: "Jump to Audio and transport settings"
                        onClicked: settingsScroll.scrollTo(0)
                    }
                    V130ChoiceBtn {
                        objectName: "settingsJumpAutomation"
                        text: "Automation"
                        selected: settingsSectionBar.activeSection === "automation"
                        Accessible.name: "Jump to Automation settings"
                        onClicked: settingsPage.jumpToItem(automationCard)
                    }
                    V130ChoiceBtn {
                        objectName: "settingsJumpTray"
                        text: "Tray & help"
                        selected: settingsSectionBar.activeSection === "tray"
                        Accessible.name: "Jump to Tray and help settings"
                        onClicked: settingsScroll.scrollTo(settingsScroll.maxY)
                    }
                }
            }
        }
    }

    Rectangle {
        Layout.fillWidth: true
        Layout.leftMargin: settingsPage.leftInset
        Layout.rightMargin: settingsPage.rightInset
        implicitHeight: 1
        color: Look.t.highContrast ? Look.t.border : Look.t.card_edge
        opacity: Look.t.highContrast ? 1.0 : (settingsScroll.contentY > 2 ? 1.0 : 0.28)
        Behavior on opacity { NumberAnimation { duration: Look.t.motionRow } }
        Accessible.ignored: true
    }

    Page {
        id: settingsScroll
        Layout.fillWidth: true
        Layout.fillHeight: true
        topEdgeColor: Look.t.pane_top
        bottomEdgeColor: Look.t.pane_bottom
        edgeDividers: false
        scrollName: "Settings scroll bar"

    GridLayout {
        id: settingsGrid
        Layout.topMargin: 6
        columns: settingsPage.twoCol ? 2 : 1
        columnSpacing: 16
        rowSpacing: 14
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.twoCol ? 1360 : settingsPage.cardMaxWidth

        // Left column: audio input, transport, routing & capture, and tray/background.
        ColumnLayout {
            spacing: 14
            Layout.fillWidth: true
            Layout.preferredWidth: settingsPage.twoCol
                                   ? Math.min(settingsPage.cardMaxWidth, Math.ceil(settingsPage.gridAvail * 0.56))
                                   : -1
            Layout.maximumWidth: settingsPage.cardMaxWidth
            Layout.alignment: Qt.AlignTop

            Surface {
                objectName: "settingsInputCard"
                spacing: 2
                Layout.fillWidth: true
                Layout.maximumWidth: settingsPage.cardMaxWidth
                Title { text: "Audio input"; bottomPadding: 10 }
                Repeater {
                    model: settingsPage.m.settings.input
                    delegate: ColumnLayout {
                        id: inputWrap
                        required property var modelData
                        required property int index
                        readonly property var p: modelData.proxy
                        visible: p.shown
                        spacing: 0
                        Layout.fillWidth: true
                        Hairline {
                            visible: inputWrap.index > 0
                            Layout.topMargin: 2
                            Layout.bottomMargin: 2
                        }
                        RowLayout {
                            id: inputRow
                            spacing: 12
                            Layout.fillWidth: true
                            Layout.leftMargin: 10
                            Layout.rightMargin: 10
                            Layout.minimumHeight: 44
                            Text {
                                textFormat: Text.PlainText
                                text: inputWrap.modelData.label
                                color: !inputWrap.p.enabled ? Look.t.text_muted : Look.t.text_primary
                                font.pixelSize: Look.fsBody
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                                Layout.alignment: Qt.AlignVCenter
                            }
                            Picker {
                                m: settingsPage.m
                                proxy: inputWrap.p
                                implicitWidth: 210
                                implicitHeight: 30
                                Layout.preferredWidth: Math.min(210, Math.max(160, Math.floor((inputRow.width + 20) * 0.45)))
                                Layout.alignment: Qt.AlignVCenter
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

                Rectangle {
                    implicitWidth: transportChoiceRow.implicitWidth + 6
                    implicitHeight: transportChoiceRow.implicitHeight + 6
                    radius: Look.t.radiusControl + 3
                    color: Look.t.data_surface
                    border.color: Look.t.border_strong
                    Layout.leftMargin: 10
                    Accessible.role: Accessible.Grouping
                    Accessible.name: "Audio transport mode"
                    Row {
                        id: transportChoiceRow
                        x: 3
                        y: 3
                        spacing: 2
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
                }

                StatusText {
                    objectName: "apoStatusEvidence"
                    text: !transportCard.v ? ""
                        : !transportCard.showFullApoActions && transportCard.v.apoFaultCount === 0
                          ? "Active: Virtual cable \u00b7 zero-admin virtual microphone routing"
                          : (!transportCard.v.apoInstalled && transportCard.v.isWindows && transportCard.v.apoFaultCount === 0
                             ? "Direct APO: Not installed on the selected microphone"
                             : transportCard.v.apoEvidenceText)
                    font.pixelSize: Look.fsBody
                    font.features: { "tnum": 1 }
                    color: transportCard.v && transportCard.v.apoFaultCount > 0
                           ? Look.t.status_bad_text
                           : transportCard.v && transportCard.v.apoAlive
                             ? Look.t.status_ok_text
                             : Look.t.text_muted
                    wrapMode: Text.Wrap
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    Layout.fillWidth: true
                }

                readonly property bool showFullApoActions: !!transportCard.v
                                                           && (transportCard.v.processingTransport === "direct_apo"
                                                               || transportCard.v.apoInstalled)

                Disclosure {
                    id: apoManageDisclosure
                    objectName: "apoManageDisclosure"
                    visible: !!transportCard.v && transportCard.v.isWindows && !transportCard.showFullApoActions
                    m: settingsPage.m
                    text: "Set up Direct APO"
                    subject: "Direct APO"
                    Layout.fillWidth: true
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                }

                Flow {
                    visible: !!transportCard.v && transportCard.v.isWindows
                             && (transportCard.showFullApoActions || apoManageDisclosure.open || transportCard.v.apoFaultCount > 0)
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    PushButton {
                        objectName: "apoInstallBtn"
                        visible: transportCard.showFullApoActions || apoManageDisclosure.open
                        text: "Install Direct APO"
                        look: !!transportCard.v && !transportCard.v.apoInstalled
                              ? (transportCard.v.processingTransport === "direct_apo" ? "primary" : "soft")
                              : "plain"
                        enabled: !!transportCard.v && !transportCard.v.apoActionBusy
                        Accessible.name: "Install Direct APO"
                        Accessible.description: "Installs the Direct APO on the selected microphone (requires Windows administrator approval)."
                        onClicked: if (transportCard.v) transportCard.v.installDirectApo()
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

                Flow {
                    visible: !!transportCard.v && transportCard.v.isWindows
                             && (transportCard.showFullApoActions || apoManageDisclosure.open)
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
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
                        look: !!transportCard.v && transportCard.v.apoInstalled ? "danger" : "plain"
                        enabled: !!transportCard.v && !transportCard.v.apoActionBusy && transportCard.v.apoInstalled
                        Accessible.name: "Uninstall Direct APO"
                        Accessible.description: "Removes all journaled Direct APO registrations (requires Windows administrator approval)."
                        onClicked: if (transportCard.v) transportCard.v.uninstallDirectApo()
                    }
                }

                Hairline {
                    visible: !!transportCard.v && transportCard.v.isWindows
                             && (transportCard.showFullApoActions || apoManageDisclosure.open)
                }

                V130SwitchRow {
                    visible: !!transportCard.v && transportCard.v.isWindows
                             && (transportCard.showFullApoActions || apoManageDisclosure.open)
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
                    Layout.leftMargin: 10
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
                    Layout.rightMargin: 10
                    Layout.fillWidth: true
                    onTextChanged: if (text !== "") apoMsgFade.restart()
                    FadeIn on opacity { id: apoMsgFade }
                }

                Hairline {}

                ColumnLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    Text {
                        textFormat: Text.PlainText
                        text: "Test audio route (2 s)"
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
                            text: "Voice check"
                            look: !!transportCard.v && transportCard.v.apoInstalled ? "primary" : "plain"
                            enabled: !!transportCard.v && !transportCard.v.verifyBusy
                            Accessible.name: "Run 2-second voice check"
                            Accessible.description: "Records 2 seconds of speech and verifies Direct APO block flow and fault counts."
                            onClicked: if (transportCard.v) transportCard.v.runApoVoiceCheck()
                        }
                        PushButton {
                            objectName: "verifyEchoBtn"
                            text: "Echo probe"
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

            Repeater {
                model: settingsPage.leftCards
                delegate: SettingsMenuCard {}
            }
        }

        // Right column: voice protection, desktop automation, and help.
        ColumnLayout {
            spacing: 14
            Layout.fillWidth: true
            Layout.preferredWidth: settingsPage.twoCol
                                   ? Math.min(settingsPage.cardMaxWidth, Math.floor(settingsPage.gridAvail * 0.44))
                                   : -1
            Layout.maximumWidth: settingsPage.cardMaxWidth
            Layout.alignment: Qt.AlignTop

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

                Caption {
                    objectName: "settingsV130InspectorHint"
                    text: "Quick-access controls also live inside Input cleanup and Noise suppression in the Signal chain."
                    font.pixelSize: Look.fsBody
                    wrapMode: Text.Wrap
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    Layout.fillWidth: true
                }

                Hairline {}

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
                    font.pixelSize: Look.fsBody
                    font.features: { "tnum": 1 }
                    color: protectionCard.v && protectionCard.v.aecEnabled && protectionCard.v.aecActive
                           ? Look.t.status_ok_text : Look.t.text_muted
                    wrapMode: Text.Wrap
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    Layout.fillWidth: true
                }

                Rectangle {
                    id: aecModeRow
                    visible: !!protectionCard.v && protectionCard.v.aecEnabled
                    opacity: visible ? 1 : 0
                    implicitWidth: aecModeInner.implicitWidth + 6
                    implicitHeight: aecModeInner.implicitHeight + 6
                    radius: Look.t.radiusControl + 3
                    color: Look.t.data_surface
                    border.color: Look.t.border_strong
                    Layout.leftMargin: 10
                    Accessible.role: Accessible.Grouping
                    Accessible.name: "AEC suppression mode"
                    Behavior on opacity {
                        NumberAnimation { duration: Look.t.motionCrossfade; easing.type: Easing.OutCubic }
                    }
                    Row {
                        id: aecModeInner
                        x: 3
                        y: 3
                        spacing: 2
                        Repeater {
                            model: [
                                { key: "conservative", label: "Gentle" },
                                { key: "moderate", label: "Moderate" },
                                { key: "aggressive", label: "Strong" }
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
                }

                Hairline {}

                V130SwitchRow {
                    switchName: "vgClickDuckingSwitch"
                    label: "Click ducking"
                    note: "Softens sharp keyboard and mouse clicks."
                    checkedState: !!protectionCard.v && protectionCard.v.vgClickDuckingEnabled
                    onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgClickDuckingEnabled(next) }
                }

                V130SwitchRow {
                    switchName: "vgPopGuardSwitch"
                    label: "Pop guard"
                    note: "Raises high-pass briefly on mic plosives."
                    checkedState: !!protectionCard.v && protectionCard.v.vgPopGuardEnabled
                    onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgPopGuardEnabled(next) }
                }

                V130SwitchRow {
                    switchName: "vgSpeechProtectionSwitch"
                    label: "Speech protection"
                    note: "Blends dry voice back past your ceiling."
                    checkedState: !!protectionCard.v && protectionCard.v.vgSpeechProtectionEnabled
                    onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setVgSpeechProtectionEnabled(next) }
                }

                StatusText {
                    objectName: "vgEvidenceText"
                    text: protectionCard.v ? protectionCard.v.vgEvidenceText : ""
                    font.pixelSize: Look.fsBody
                    font.features: { "tnum": 1 }
                    wrapMode: Text.Wrap
                    Layout.leftMargin: 10
                    Layout.rightMargin: 10
                    Layout.fillWidth: true
                }

                Disclosure {
                    id: tuningDisclosure
                    objectName: "voiceProtectionTuningDisclosure"
                    m: settingsPage.m
                    text: "Protection tuning"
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
                                    ? "Auto (adaptive)" : Math.round(protectionCard.v.aecFixedDelayMs) + " ms")
                                 : "Auto (adaptive)"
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

                Hairline {}

                Disclosure {
                    id: settingsDfDisclosure
                    objectName: "settingsDfOptionsDisclosure"
                    visible: !settingsPage.dfBackendActive
                    m: settingsPage.m
                    text: "DeepFilter options · inactive under RNNoise"
                    subject: "DeepFilter"
                    Layout.fillWidth: true
                }

                ColumnLayout {
                    visible: settingsPage.dfBackendActive || settingsDfDisclosure.open
                    spacing: 10
                    Layout.fillWidth: true

                    Text {
                        visible: settingsPage.dfBackendActive
                        textFormat: Text.PlainText
                        text: "DeepFilter"
                        color: Look.t.text_muted
                        font.pixelSize: Look.fsCaption
                        font.weight: Font.Medium
                        wrapMode: Text.Wrap
                        Layout.leftMargin: 10
                        Layout.rightMargin: 10
                        Layout.fillWidth: true
                    }

                    V130SwitchRow {
                        switchName: "dfVoiceHoldSwitch"
                        label: "DeepFilter Voice Hold"
                        note: "Keeps quiet trailing syllables intact."
                        dimSwitch: !settingsPage.dfBackendActive
                        checkedState: !!protectionCard.v && protectionCard.v.dfVoiceHoldEnabled
                        onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setDfVoiceHoldEnabled(next) }
                    }

                    V130SwitchRow {
                        switchName: "dfAdaptiveLadderSwitch"
                        label: "Adaptive CPU ladder"
                        note: "Steps down model tier on CPU spikes."
                        dimSwitch: !settingsPage.dfBackendActive
                        checkedState: !!protectionCard.v && protectionCard.v.dfAdaptiveLadderEnabled
                        onToggleRequested: next => { if (protectionCard.v) protectionCard.v.setDfAdaptiveLadderEnabled(next) }
                    }

                    StatusText {
                        objectName: "dfEvidenceText"
                        visible: !!protectionCard.v
                                 && (protectionCard.v.dfVoiceHoldEnabled || protectionCard.v.dfAdaptiveLadderEnabled)
                        text: protectionCard.v ? protectionCard.v.dfEvidenceText : ""
                        font.pixelSize: Look.fsBody
                        font.features: { "tnum": 1 }
                        wrapMode: Text.Wrap
                        Layout.leftMargin: 10
                        Layout.rightMargin: 10
                        Layout.fillWidth: true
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
                        Layout.rightMargin: 10
                        Layout.fillWidth: true
                    }
                }

                Hairline {
                    visible: !!automationCard.v && automationCard.v.isWindows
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

                Hairline {
                    visible: !!automationCard.v && automationCard.v.isWindows
                }

                V130SwitchRow {
                    visible: !!automationCard.v && automationCard.v.isWindows
                    switchName: "statusPillSwitch"
                    label: "Floating status pill"
                    note: "Shows a compact always-on-top live/mute indicator in the chosen screen corner."
                    checkedState: !!automationCard.v && automationCard.v.statusPillEnabled
                    onToggleRequested: next => { if (automationCard.v) automationCard.v.setStatusPillEnabled(next) }
                }

                Rectangle {
                    visible: !!automationCard.v && automationCard.v.isWindows && automationCard.v.statusPillEnabled
                    implicitWidth: pillCornerRow.implicitWidth + 6
                    implicitHeight: pillCornerRow.implicitHeight + 6
                    radius: Look.t.radiusControl + 3
                    color: Look.t.data_surface
                    border.color: Look.t.border_strong
                    Layout.leftMargin: 10
                    Accessible.role: Accessible.Grouping
                    Accessible.name: "Status pill corner"
                    Flow {
                        id: pillCornerRow
                        x: 3
                        y: 3
                        width: Math.min(implicitWidth, Math.max(120, automationCard.width - 96))
                        spacing: 2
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
                }

                Hairline {
                    visible: !!automationCard.v && automationCard.v.isWindows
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
                            Text {
                                textFormat: Text.PlainText
                                text: ruleRow.modelData.process_name
                                color: Look.t.text_primary
                                font.pixelSize: Look.fsBody
                                elide: Text.ElideRight
                                Layout.preferredWidth: 116
                                Layout.maximumWidth: 160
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
                        }
                    }

                    Caption {
                        visible: !!automationCard.v && automationCard.v.appPresetRules.length === 0
                        text: "No app rules yet. Match a process name such as discord.exe to switch presets automatically."
                        font.pixelSize: Look.fsCaption
                        wrapMode: Text.Wrap
                        Layout.leftMargin: 10
                        Layout.rightMargin: 10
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
                            Layout.preferredWidth: 132
                            Layout.minimumWidth: 88
                        }
                        InputField {
                            id: rulePresetInput
                            objectName: "appRulePresetInput"
                            placeholderText: "builtin:broadcast"
                            Accessible.role: Accessible.EditableText
                            Accessible.name: "Preset identifier for app preset rule"
                            Layout.fillWidth: true
                            Layout.minimumWidth: 96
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

            Repeater {
                model: settingsPage.rightCards
                delegate: SettingsMenuCard {}
            }
        }
    }
    }
}
