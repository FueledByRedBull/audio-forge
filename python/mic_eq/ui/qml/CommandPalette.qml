// The command palette over the main scene: a search field above the window's commands. Typing
// filters the rows, Up and Down select one, Enter runs it and Esc closes without changing
// anything. Left and Right step the draft of a numeric setting, which only Enter applies.
// `commands` is the model (command_palette.CommandPalette); `backdrop` is the pane the glass
// blurs and centres the palette on. The popup lives in the window overlay, so its place is
// mapped from the pane's.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic

// A Dialog rather than a plain Popup for its title, which names the dialog a screen reader
// enters; it shows no title bar or buttons.
Dialog {
    id: overlay
    required property var commands
    property Item backdrop: null
    // Where focus was when the palette opened; it goes back there when the palette closes.
    property Item origin: null
    // Where focus goes instead when the origin is gone or hidden by then.
    property Item fallbackFocus: null
    readonly property bool shown: commands.shown
    // 0 while closed and 1 while open; the panel drops in by it.
    property real progress: 0
    readonly property real drop: Look.reducedMotion ? 0 : 12
    readonly property Item area: overlay.backdrop
    readonly property point areaPos: {
        if (!area || !overlay.parent)
            return Qt.point(0, 0)
        // mapToItem alone makes no binding; reading x and y re-maps the pane when it moves.
        void area.x
        void area.y
        return area.mapToItem(overlay.parent, 0, 0)
    }

    parent: Overlay.overlay
    title: "Command palette"
    header: null
    footer: null
    modal: true
    dim: true
    padding: 0
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    width: Math.min(560, (area ? area.width : (parent ? parent.width : 0)) - 32)
    height: content.implicitHeight + 24
    x: area ? areaPos.x + (area.width - width) / 2 : (parent ? (parent.width - width) / 2 : 0)
    y: areaPos.y + 24

    // Under reduced motion the panel does not drop in; it only fades. A spring, so a reopen
    // while it rises carries on from where it is and how fast it moves.
    Behavior on progress {
        enabled: !Look.reducedMotion
        SpringAnimation {
            id: move
            objectName: "paletteMove"
            spring: Look.t.springPanel.spring
            damping: Look.t.springPanel.damping
            mass: Look.t.springPanel.mass
            epsilon: Look.t.springPanel.epsilon
        }
    }

    // The popup holds the input until `exit` ends, so the exit is the fade alone: once the
    // panel is clear, the scene under it takes clicks again. Its rise goes on unseen.
    enter: Transition {
        NumberAnimation {
            id: fade
            objectName: "paletteFade"
            property: "opacity"
            to: 1
            duration: Look.t.motionCrossfade
            easing.type: Easing.OutCubic
        }
    }
    exit: Transition {
        NumberAnimation {
            id: fadeOut
            objectName: "paletteFadeOut"
            property: "opacity"
            to: 0
            duration: Look.t.motionCrossfade
            easing.type: Easing.InCubic
        }
    }

    // The scene behind the open palette dims, and brightens again as it closes. Qt sets the
    // scrim's opacity to 1 on open and 0 on close, and drops it when the exit ends.
    Overlay.modal: Rectangle {
        objectName: "paletteScrim"
        color: Look.t.reducedTransparency ? Look.t.scrim_solid : Look.t.scrim
        // On close it clears on the palette's own curve, so the two leave together.
        Behavior on opacity {
            id: scrimFade
            NumberAnimation {
                duration: Look.t.motionCrossfade
                easing.type: scrimFade.targetValue > 0 ? Easing.OutCubic : Easing.InCubic
            }
        }
    }

    onShownChanged: {
        progress = shown ? 1 : 0
        if (shown) {
            const w = overlay.backdrop ? overlay.backdrop.Window.window
                : (overlay.parent ? overlay.parent.Window.window : null)
            origin = w ? w.activeFocusItem : null
            // A closed panel fades in from clear (Popup puts back the opacity an exit started
            // from). While the exit still runs, opening cancels it and the fade turns back from
            // where it is.
            if (!overlay.visible)
                overlay.opacity = 0
            if (!overlay.opened)
                overlay.open()
            field.text = ""
            field.forceActiveFocus(Qt.ShortcutFocusReason)
        } else {
            if (overlay.visible)
                overlay.close()
            const back = origin && origin.visible && origin.enabled ? origin : fallbackFocus
            origin = null
            // As a keyboard move, so the control's focus ring shows where focus landed.
            if (back)
                back.forceActiveFocus(Qt.TabFocusReason)
        }
    }
    onAboutToHide: {
        if (overlay.commands.shown)
            overlay.commands.close()
    }

    Connections {
        target: overlay.commands
        // The rows are a new list after each change; keep the selected one in view.
        function onChanged() {
            Qt.callLater(overlay.reveal)
        }
    }
    function plain(event) {
        return (event.modifiers & (Qt.ShiftModifier | Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)) === 0
    }
    // The list glides to the selected row: the view is put where Contain leaves it to read that
    // place, then put back and sent there. A glide still under way counts as already there.
    function reveal() {
        if (commands.current < 0)
            return
        const was = list.contentY
        const heading = glide.destination
        glide.stop()
        list.contentY = heading
        list.positionViewAtIndex(commands.current, ListView.Contain)
        const target = list.contentY
        if (Look.reducedMotion || target === was)
            return
        list.contentY = was
        glide.to(target)
    }
    GlideY {
        id: glide
        view: list
    }

    background: GlassPanel {
        id: panel
        objectName: "paletteGlass"
        modal: true
        backdrop: overlay.area
        backdropRect: overlay.area
            ? Qt.rect(overlay.x - overlay.areaPos.x, overlay.y + slide.y - overlay.areaPos.y, width, height)
            : Qt.rect(0, 0, 0, 0)
        materialize: Look.reducedMotion ? overlay.opacity : overlay.progress
        transform: Translate { id: slide; y: (overlay.progress - 1) * overlay.drop }
        Accessible.ignored: true
    }

    contentItem: Item {
        implicitWidth: overlay.width
        implicitHeight: content.implicitHeight + 24
        transform: Translate { y: (overlay.progress - 1) * overlay.drop }

        Column {
            id: content
            x: 12
            y: 12
            width: parent.width - 24
            spacing: 8

            TextField {
                id: field
                objectName: "paletteSearch"
                width: parent.width
                implicitHeight: 40
                leftPadding: 12
                rightPadding: 12
                placeholderText: "Search commands"
                placeholderTextColor: Look.t.text_muted
                color: Look.t.text_primary
                selectionColor: Look.t.accent
                selectedTextColor: Look.t.text_on_accent
                font.pixelSize: Look.fsLead
                Accessible.name: "Search commands"
                Accessible.description: "Up and Down select a command, Enter runs it, Esc closes."
                onTextChanged: overlay.commands.setQuery(text)
                Keys.onUpPressed: overlay.commands.move(-1)
                Keys.onDownPressed: overlay.commands.move(1)
                // On a numeric row a plain arrow steps its value; elsewhere, or with Shift or
                // Ctrl held, the arrows move the cursor.
                Keys.onLeftPressed: event => event.accepted = overlay.plain(event) && overlay.commands.adjust(-1)
                Keys.onRightPressed: event => event.accepted = overlay.plain(event) && overlay.commands.adjust(1)
                Keys.onReturnPressed: event => { if (!event.isAutoRepeat) overlay.commands.run() }
                Keys.onEnterPressed: event => { if (!event.isAutoRepeat) overlay.commands.run() }
                Keys.onEscapePressed: overlay.commands.close()
                // Focus stays in the palette until it closes.
                Keys.onTabPressed: event => event.accepted = true
                Keys.onBacktabPressed: event => event.accepted = true
                background: Rectangle {
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.color: Look.t.control_edge
                    FocusRing { visible: field.activeFocus }
                }
            }

            ListView {
                id: list
                objectName: "paletteList"
                width: parent.width
                height: Math.min(contentHeight, Math.max(120, (overlay.parent ? overlay.parent.height : 0) * 0.55))
                visible: count > 0
                clip: true
                interactive: contentHeight > height
                boundsBehavior: Look.reducedMotion ? Flickable.StopAtBounds : Flickable.DragAndOvershootBounds
                keyNavigationEnabled: false
                activeFocusOnTab: false
                model: overlay.commands.rows
                WheelHandler {
                    enabled: glide.moving && (list.atYBeginning || list.atYEnd)
                    target: null
                    acceptedDevices: PointerDevice.AllDevices
                    onWheel: event => {
                        event.accepted = false
                        glide.stop()
                    }
                }
                Accessible.role: Accessible.List
                Accessible.name: "Commands"
                delegate: Rectangle {
                    id: row
                    required property var modelData
                    required property int index
                    readonly property bool selected: index === overlay.commands.current
                    // The selected and hovered fills are the highlight under a contrast theme: all their text is the highlighted text.
                    readonly property bool plainInk: (selected || pointer.containsMouse || pointer.pressed) && Look.t.highContrast
                    width: ListView.view.width
                    height: Math.max(44, texts.implicitHeight + 12)
                    radius: Look.t.radiusControl
                    // A row darkens as the pointer goes down on it, including the selected row.
                    color: pointer.pressed ? Look.t.control_pressed
                           : selected ? Look.t.accent_fill
                           : pointer.containsMouse ? Look.t.control_hover : "transparent"
                    border.color: selected ? Look.t.accent_edge : "transparent"
                    // Under high contrast, pressed shares the accent fill; an inset outline marks hold.
                    Rectangle {
                        objectName: "hcPressOutline"
                        anchors.fill: parent
                        anchors.margins: 2
                        radius: Math.max(0, parent.radius - 2)
                        color: "transparent"
                        border.width: 2
                        border.color: Look.t.hover_text
                        visible: pointer.pressed && Look.t.highContrast
                    }
                    enabled: modelData.enabled
                    Accessible.role: Accessible.ListItem
                    Accessible.name: modelData.value ? modelData.title + ": " + modelData.value : modelData.title
                    Accessible.description: modelData.description
                    Accessible.selectable: true
                    Accessible.selected: selected
                    // Activating a row from assistive technology runs it, as Enter does.
                    Accessible.onPressAction: {
                        overlay.commands.select(row.index)
                        overlay.commands.run()
                    }
                    MouseArea {
                        id: pointer
                        anchors.fill: parent
                        hoverEnabled: true
                        // A click selects a row; a click on the selected row runs it.
                        onClicked: overlay.commands.clickAt(row.index)
                        Accessible.ignored: true
                    }
                    Column {
                        id: texts
                        anchors.left: parent.left
                        anchors.right: trailing.left
                        anchors.leftMargin: 10
                        anchors.rightMargin: 8
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 2
                        Text {
                            width: parent.width
                            text: row.modelData.title
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            color: row.plainInk ? Look.t.hover_text
                                : !row.enabled ? (row.selected ? Look.t.text_muted : Look.t.action_disabled_text)
                                : row.selected ? Look.t.hover_text : Look.t.text_primary
                            font.pixelSize: Look.fsBody
                            Accessible.ignored: true
                        }
                        Row {
                            width: parent.width
                            spacing: 6
                            Text {
                                width: Math.min(implicitWidth, parent.width - (callers.visible ? callers.implicitWidth + 6 : 0))
                                text: row.modelData.detail
                                textFormat: Text.PlainText
                                elide: Text.ElideRight
                                color: row.plainInk ? Look.t.hover_text : Look.t.text_muted
                                font.pixelSize: Look.fsCaption
                                Accessible.ignored: true
                            }
                            Text {
                                id: callers
                                objectName: "paletteCallers"
                                visible: text !== ""
                                text: row.modelData.callers
                                textFormat: Text.PlainText
                                color: row.plainInk ? Look.t.hover_text : Look.t.callers_affected_text
                                font.pixelSize: Look.fsCaption
                                Accessible.ignored: true
                            }
                        }
                    }
                    Row {
                        id: trailing
                        anchors.right: parent.right
                        anchors.rightMargin: 10
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 4
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: row.modelData.value
                            textFormat: Text.PlainText
                            color: row.plainInk ? Look.t.hover_text
                                : row.modelData.draft ? Look.t.accent_text : Look.t.text_muted
                            font.pixelSize: Look.fsBody
                            font.weight: row.modelData.draft ? Font.DemiBold : Font.Normal
                            font.features: { "tnum": 1 }
                            Accessible.ignored: true
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            leftPadding: 6
                            text: row.modelData.group
                            textFormat: Text.PlainText
                            color: row.plainInk ? Look.t.hover_text : row.selected ? Look.t.text_muted : Look.t.text_dim
                            font.pixelSize: Look.fsCaption
                            Accessible.ignored: true
                        }
                    }
                }
            }

            Text {
                objectName: "paletteEmpty"
                width: parent.width
                visible: list.count === 0
                topPadding: 8
                bottomPadding: 8
                horizontalAlignment: Text.AlignHCenter
                text: overlay.commands.noMatchText
                textFormat: Text.PlainText
                color: Look.t.text_muted
                font.pixelSize: Look.fsBody
            }

            // The keys, named as they are on the keyboard.
            Flow {
                width: parent.width
                spacing: 12
                Repeater {
                    model: [
                        { "keys": ["Up", "Down"], "text": "select" },
                        { "keys": ["Enter"], "text": "run" },
                        { "keys": ["Left", "Right"], "text": "change a value" },
                        { "keys": ["Esc"], "text": "close" },
                    ]
                    delegate: Row {
                        id: hint
                        required property var modelData
                        spacing: 4
                        Accessible.role: Accessible.StaticText
                        Accessible.name: modelData.keys.join(" and ") + ": " + modelData.text
                        Repeater {
                            model: hint.modelData.keys
                            delegate: EscChip {
                                required property string modelData
                                text: modelData
                            }
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: hint.modelData.text
                            textFormat: Text.PlainText
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                            Accessible.ignored: true
                        }
                    }
                }
            }
        }
    }
}
