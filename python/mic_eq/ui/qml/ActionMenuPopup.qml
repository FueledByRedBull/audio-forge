// The menu a button opens: the entries of an ActionMenu (action_menu.py), read each time it
// opens, so it lists what is current. A submenu opens beside its entry; the keyboard moves
// through it as through any menu, Esc closes it and focus goes back to the button.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic

Menu {
    id: menu

    // The ActionMenu shown; a submenu gets its own from its entry.
    property var source: null

    // Under `item`, as a button's menu opens.
    function openUnder(item, model) {
        source = model
        popup(item, 0, item.height + 4)
    }

    onAboutToShow: fill()
    onClosed: clear()

    function clear() {
        while (count > 0) {
            const sub = menuAt(0)
            if (sub)
                removeMenu(sub)
            else
                removeItem(itemAt(0))
        }
    }

    function fill() {
        clear()
        if (!source)
            return
        for (const row of source.entries()) {
            if (row.separator)
                addItem(separator.createObject(null))
            else if (row.submenu)
                addMenu(submenu().createObject(null, { source: row.submenu, title: row.text, enabled: row.enabled }))
            else
                addItem(entry.createObject(null, { row: row, owner: menu.source }))
        }
    }

    topPadding: 6
    bottomPadding: 6
    leftPadding: 6
    rightPadding: 6
    overlap: 4
    delegate: Entry {}
    // As wide as the widest entry, so no label or shortcut is cut off; the list itself
    // reports no width of its own.
    contentWidth: {
        let widest = 0
        for (let i = 0; i < count; ++i) {
            const entry = itemAt(i)
            if (entry)
                widest = Math.max(widest, entry.implicitWidth)
        }
        return widest
    }

    background: Rectangle {
        implicitWidth: 220
        color: Look.t.control_surface
        border.color: Look.t.border_strong
        radius: Look.t.radiusControl
    }

    // One help line for the entry under the pointer or the keyboard.
    Tip {
        id: entryTip
        delay: 500
    }

    component Entry: MenuItem {
        id: item
        // The entry as ActionMenu.entries() gives it; unset for a submenu's own entry.
        property var row: null
        property var owner: null
        readonly property string tipText: row ? row.toolTip : ""
        // A submenu's own entry has no row: it shows the submenu's title.
        text: row ? row.text : subMenu ? subMenu.title : ""
        enabled: row ? row.enabled : true
        checkable: row ? row.checkable : false
        checked: row ? row.checked : false
        implicitHeight: 34
        leftPadding: 34
        rightPadding: 18
        onTriggered: if (row) owner.activate(row.index)
        onHighlightedChanged: {
            if (highlighted && tipText !== "") {
                entryTip.parent = item
                entryTip.text = tipText
                entryTip.open()
            } else if (entryTip.parent === item) {
                entryTip.close()
            }
        }
        Accessible.description: tipText
        contentItem: Row {
            spacing: 18
            Text {
                text: item.text
                textFormat: Text.PlainText
                color: !item.enabled ? Look.t.action_disabled_text
                     : item.highlighted ? Look.t.hover_text : Look.t.text_primary
                font.pixelSize: Look.fsBody
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                visible: text !== ""
                text: item.row ? item.row.shortcut : ""
                textFormat: Text.PlainText
                color: Look.t.text_muted
                font.pixelSize: Look.fsCaption
                anchors.verticalCenter: parent.verticalCenter
            }
        }
        indicator: Text {
            x: 10
            anchors.verticalCenter: parent.verticalCenter
            visible: item.checkable && item.checked
            text: "✓"
            textFormat: Text.PlainText
            color: item.highlighted ? Look.t.hover_text : Look.t.text_primary
            font.pixelSize: Look.fsBody
        }
        arrow: Text {
            x: item.width - width - 8
            anchors.verticalCenter: parent.verticalCenter
            visible: item.subMenu !== null
            text: "›"
            textFormat: Text.PlainText
            color: item.highlighted ? Look.t.hover_text : Look.t.text_muted
            font.pixelSize: Look.fsLead
        }
        background: Rectangle {
            radius: 6
            color: item.highlighted && item.enabled ? Look.t.control_hover : "transparent"
        }
    }

    Component {
        id: entry
        Entry {}
    }

    Component {
        id: separator
        MenuSeparator {
            contentItem: Rectangle {
                implicitHeight: 1
                color: Look.t.border
            }
        }
    }

    // A submenu is this same type, which QML refuses to nest in its own declaration; it is
    // loaded when a menu first holds one.
    property Component submenuComponent: null
    function submenu() {
        if (!submenuComponent)
            submenuComponent = Qt.createComponent("ActionMenuPopup.qml")
        return submenuComponent
    }
}
