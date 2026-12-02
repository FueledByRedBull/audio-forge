// The round mark at the start of a route check line: a check that passed, "!" to act on, or
// "i" for a note.
import QtQuick

Rectangle {
    property string kind: "ok"
    implicitWidth: 26
    implicitHeight: 26
    radius: 13
    color: kind === "ok" ? Look.t.status_ok_fill : kind === "warn" ? Look.t.status_warn_surface
                                                                   : Look.t.status_note_fill
    border.color: kind === "warn" ? Look.t.status_warn_border : Look.t.tile_edge
    Accessible.ignored: true
    LineIcon {
        anchors.centerIn: parent
        width: 12
        height: 12
        grid: 12
        stroke: parent.kind === "ok" ? Look.t.status_ok_text : parent.kind === "warn" ? Look.t.status_warn_text
                                                                                       : Look.t.text_muted
        path: parent.kind === "ok" ? Look.checkPath : parent.kind === "warn" ? "M6 2.5v4.5M6 9.5v.2"
                                                                               : "M6 5.5v3.5M6 3v.2"
    }
}
