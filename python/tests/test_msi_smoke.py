"""Tests for MSI payload validation helpers."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

import msi_smoke


def _bundle(root: Path, marker: bytes = b"payload") -> Path:
    bundle = root / "AudioForge"
    (bundle / "_internal").mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"exe")
    (bundle / "_internal" / "asset.bin").write_bytes(marker)
    return bundle


def test_compare_payload_accepts_identical_trees(tmp_path: Path) -> None:
    expected = _bundle(tmp_path / "expected")
    actual = _bundle(tmp_path / "actual")
    msi_smoke._compare_payload(expected, actual)


def test_compare_payload_rejects_changed_file(tmp_path: Path) -> None:
    expected = _bundle(tmp_path / "expected")
    actual = _bundle(tmp_path / "actual", marker=b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        msi_smoke._compare_payload(expected, actual)


def test_msi_product_version_uses_release_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _bundle(tmp_path / "payload")
    (payload / "_internal" / "audioforge-build.json").write_text(
        '{"version": "1.12.0"}\n', encoding="utf-8"
    )
    msi = tmp_path / "AudioForge.msi"
    msi.write_bytes(b"msi")
    monkeypatch.setattr(msi_smoke, "_read_msi_product_version", lambda _msi: "1.12.0")

    with pytest.raises(RuntimeError, match="mapped to '1.12.99'"):
        msi_smoke._assert_msi_product_version(msi, payload)

    monkeypatch.setattr(msi_smoke, "_read_msi_product_version", lambda _msi: "1.12.99")
    msi_smoke._assert_msi_product_version(msi, payload)


@pytest.mark.skipif(sys.platform != "win32", reason="MSI flow is Windows-only")
def test_validate_msi_rejects_wrong_product_version_before_msiexec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _bundle(tmp_path / "payload")
    (payload / "_internal" / "audioforge-build.json").write_text(
        '{"version": "1.12.0"}\n', encoding="utf-8"
    )
    msi = tmp_path / "AudioForge.msi"
    msi.write_bytes(b"msi")
    monkeypatch.setattr(msi_smoke, "check_dist_bundle", lambda _payload: [])
    monkeypatch.setattr(msi_smoke, "_read_msi_product_version", lambda _msi: "1.12.0")
    monkeypatch.setattr(
        msi_smoke,
        "_msiexec",
        lambda: pytest.fail("ProductVersion mismatch must precede msiexec"),
    )

    with pytest.raises(RuntimeError, match="mapped to '1.12.99'"):
        msi_smoke.validate_msi(msi, payload)


@pytest.mark.skipif(sys.platform != "win32", reason="MSI flow is Windows-only")
def test_validate_msi_accepts_distinct_upgrade_payload_and_checks_current_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_payload = _bundle(tmp_path / "old", marker=b"old-payload")
    current_payload = _bundle(tmp_path / "current", marker=b"new-payload")
    old_msi = tmp_path / "AudioForge-old.msi"
    current_msi = tmp_path / "AudioForge-current.msi"
    old_msi.write_bytes(b"old-msi")
    current_msi.write_bytes(b"current-msi")
    local_appdata = tmp_path / "local-appdata"
    appdata = tmp_path / "appdata"
    desktop_shortcut = tmp_path / "desktop" / "AudioForge.lnk"
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(appdata))
    monkeypatch.setattr(msi_smoke, "_msiexec", lambda: "fake-msiexec")
    monkeypatch.setattr(msi_smoke, "_desktop_shortcut_path", lambda: desktop_shortcut)
    monkeypatch.setattr(msi_smoke, "_msi_has_component", lambda _msi, _comp: True)
    comparisons: list[tuple[Path, Path, bytes]] = []
    original_compare = msi_smoke._compare_payload
    reg_desktop_shortcut = False

    def record_compare(expected: Path, actual: Path) -> None:
        marker = (actual / "_internal" / "asset.bin").read_bytes()
        comparisons.append((expected.resolve(), actual.resolve(), marker))
        original_compare(expected, actual)

    monkeypatch.setattr(msi_smoke, "_compare_payload", record_compare)

    def fake_msiexec(
        _executable: str,
        args: list[str],
        *,
        allowed_exit_codes: tuple[int, ...] = (0, 3010),
    ) -> int:
        nonlocal reg_desktop_shortcut
        del allowed_exit_codes
        action = args[0]
        if action == "/a":
            target = Path(next(value.split("=", 1)[1] for value in args if value.startswith("TARGETDIR=")))
            source = old_payload if str(old_msi) in args else current_payload
            shutil.copytree(source, target, dirs_exist_ok=True)
            return 0
        if action == "/i":
            install_root = local_appdata / "AudioForge"
            if "/l*v" in args:
                log_path = Path(args[args.index("/l*v") + 1])
                log_path.write_text(
                    "Product: AudioForge -- A newer version of AudioForge is already installed.\n",
                    encoding="utf-8",
                )
                raise msi_smoke.MsiCommandError(args, 1638, "downgrade")
            source = old_payload if str(old_msi) in args else current_payload
            shutil.rmtree(install_root, ignore_errors=True)
            shutil.copytree(source, install_root)
            shortcut = msi_smoke._shortcut_path()
            shortcut.parent.mkdir(parents=True, exist_ok=True)
            shortcut.write_bytes(b"shortcut")
            explicit_desktop = next(
                (value.split("=", 1)[1] for value in args if value.startswith("INSTALLDESKTOPSHORTCUT=")),
                None,
            )
            want_desktop = (
                explicit_desktop == "1"
                if explicit_desktop is not None
                else reg_desktop_shortcut
            )
            reg_desktop_shortcut = want_desktop
            if want_desktop:
                desktop_shortcut.parent.mkdir(parents=True, exist_ok=True)
                desktop_shortcut.write_bytes(b"desktop-shortcut")
            else:
                desktop_shortcut.unlink(missing_ok=True)
            return 0
        if action == "/fomus":
            if reg_desktop_shortcut:
                desktop_shortcut.parent.mkdir(parents=True, exist_ok=True)
                desktop_shortcut.write_bytes(b"desktop-shortcut")
            return 0
        if action == "/x":
            shutil.rmtree(local_appdata / "AudioForge", ignore_errors=True)
            msi_smoke._shortcut_path().unlink(missing_ok=True)
            desktop_shortcut.unlink(missing_ok=True)
            reg_desktop_shortcut = False
            return 0
        raise AssertionError(f"unexpected fake msiexec action: {args}")

    monkeypatch.setattr(msi_smoke, "_run_msiexec", fake_msiexec)
    monkeypatch.setattr(msi_smoke, "check_dist_bundle", lambda _payload: [])
    monkeypatch.setattr(msi_smoke, "_bundle_version", lambda _payload: "1.12.0")
    monkeypatch.setattr(msi_smoke, "_read_msi_product_version", lambda _msi: "1.12.99")

    msi_smoke.validate_msi(
        current_msi,
        current_payload,
        upgrade_from=old_msi,
    )

    assert [marker for _, _, marker in comparisons] == [
        b"new-payload",
        b"old-payload",
        b"new-payload",
        b"new-payload",
    ]
    install_root = (local_appdata / "AudioForge").resolve()
    assert any(
        actual == install_root and marker == b"old-payload"
        for _, actual, marker in comparisons
    )
    assert any(
        expected == current_payload.resolve()
        and actual == install_root
        and marker == b"new-payload"
        for expected, actual, marker in comparisons
    )


def test_msi_command_error_preserves_exit_code() -> None:
    error = msi_smoke.MsiCommandError(["/i", "AudioForge.msi"], 1638, "downgrade")

    assert error.returncode == 1638
    assert "1638" in str(error)


def test_downgrade_gate_requires_major_upgrade_message(tmp_path: Path) -> None:
    log = tmp_path / "downgrade.log"
    log.write_text(
        "MSI (s) (10:20) [12:34:56]: Product: AudioForge -- "
        "A newer version of AudioForge is already installed.\n",
        encoding="utf-8",
    )
    error = msi_smoke.MsiCommandError(["/i", "AudioForge.msi"], 1603, "")

    msi_smoke._assert_expected_downgrade(error, log)

    log.write_text(
        "MSI (s) (10:20) [12:34:56]: /l*v C:\\temp\\downgrade.log "
        "DowngradeErrorMessage property was present, but installation failed.\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="MajorUpgrade message"):
        msi_smoke._assert_expected_downgrade(error, log)


def test_msi_defines_per_user_shortcut_and_upgrade_policy() -> None:
    source = (Path(__file__).parents[2] / "installer" / "AudioForge.wxs").read_text(
        encoding="utf-8"
    )

    assert 'Scope="perUser"' in source
    assert 'UpgradeCode="' in source
    assert 'MajorUpgrade ' in source
    assert 'Id="WINDOWSBUILDNUMBER"' in source
    assert 'Name="CurrentBuildNumber"' in source
    assert 'Condition="Installed OR (VersionNT64 AND WINDOWSBUILDNUMBER &gt;= 17763)"' in source
    assert "Windows 10 version 1809" in source
    assert 'StandardDirectory Id="ProgramMenuFolder"' in source
    assert '<Shortcut' in source
    assert '<RemoveFolder Id="ApplicationProgramsFolder" On="uninstall" />' in source


def test_login_cleanup_runs_from_installed_exe_only_on_real_uninstall() -> None:
    import xml.etree.ElementTree as ET

    root = ET.parse(Path(__file__).parents[2] / "installer" / "AudioForge.wxs").getroot()
    ns = {"w": "http://wixtoolset.org/schemas/v4/wxs"}
    action = root.find(".//w:CustomAction[@Id='RemoveLoginStartup']", ns)
    assert action is not None
    assert action.attrib["Directory"] == "INSTALLFOLDER"
    assert action.attrib["ExeCommand"] == '"[INSTALLFOLDER]AudioForge.exe" --remove-login-startup'
    assert action.attrib["Execute"] == "deferred"
    assert action.attrib["Impersonate"] == "yes"
    assert action.attrib["Return"] == "ignore"
    sequence = root.find(".//w:InstallExecuteSequence/w:Custom[@Action='RemoveLoginStartup']", ns)
    assert sequence is not None
    assert sequence.attrib["Before"] == "RemoveFiles"
    assert sequence.attrib["Condition"] == 'REMOVE="ALL" AND NOT UPGRADINGPRODUCTCODE'


def test_msi_build_script_targets_x64() -> None:
    source = (Path(__file__).parents[2] / "build_msi.ps1").read_text(
        encoding="utf-8"
    )

    assert "& $WixPath build `" in source
    assert "        -arch x64 `" in source


def test_msi_ui_wizard_and_optional_desktop_shortcut() -> None:
    import xml.etree.ElementTree as ET

    root = ET.parse(Path(__file__).parents[2] / "installer" / "AudioForge.wxs").getroot()
    ns = {"w": "http://wixtoolset.org/schemas/v4/wxs"}

    # Desktop shortcut is optional, default unchecked, per-user HKCU KeyPath.
    desktop_prop = root.find(".//w:Property[@Id='INSTALLDESKTOPSHORTCUT']", ns)
    assert desktop_prop is not None
    assert desktop_prop.attrib.get("Secure") == "yes"
    assert "Value" not in desktop_prop.attrib

    assert root.find(".//w:StandardDirectory[@Id='DesktopFolder']", ns) is not None
    desktop_comp = root.find(".//w:Component[@Id='DesktopShortcut']", ns)
    assert desktop_comp is not None
    assert desktop_comp.attrib.get("Directory") == "DesktopFolder"
    assert desktop_comp.attrib.get("Condition") == "INSTALLDESKTOPSHORTCUT = 1"
    desktop_reg = desktop_comp.find("w:RegistryValue", ns)
    assert desktop_reg is not None
    assert desktop_reg.attrib.get("Root") == "HKCU"
    assert desktop_reg.attrib.get("KeyPath") == "yes"
    assert desktop_comp.find("w:Shortcut", ns) is not None

    # LaunchApplication is asyncNoWait and NEVER in InstallExecuteSequence.
    launch_ca = root.find(".//w:CustomAction[@Id='LaunchApplication']", ns)
    assert launch_ca is not None
    assert launch_ca.attrib.get("Directory") == "INSTALLFOLDER"
    assert launch_ca.attrib.get("Execute") == "immediate"
    assert launch_ca.attrib.get("Impersonate") == "yes"
    assert launch_ca.attrib.get("Return") == "asyncNoWait"

    exec_seq = root.find(".//w:InstallExecuteSequence", ns)
    assert exec_seq is not None
    exec_actions = [el.attrib.get("Action", "") for el in exec_seq.findall("w:Custom", ns)]
    assert not any("Launch" in name for name in exec_actions)

    # LAUNCHAPPLICATION default is scoped to UI sequence only.
    set_launch = root.find(".//w:SetProperty[@Id='LAUNCHAPPLICATION']", ns)
    assert set_launch is not None
    assert set_launch.attrib.get("Value") == "1"
    assert set_launch.attrib.get("Sequence") == "ui"
    assert set_launch.attrib.get("Condition") == "NOT Installed"
    assert root.find(".//w:Property[@Id='LAUNCHAPPLICATION']", ns) is None

    # Native UI wizard dialogs and error/exit dialogs.
    ui = root.find(".//w:UI[@Id='AudioForgeUI']", ns)
    assert ui is not None
    dialogs = {d.attrib["Id"]: d for d in ui.findall("w:Dialog", ns)}
    for required in (
        "WelcomeDlg",
        "MaintenanceDlg",
        "VerifyRemoveDlg",
        "PrepareDlg",
        "ProgressDlg",
        "ExitDlg",
        "UserExitDlg",
        "FatalErrorDlg",
        "CancelDlg",
        "ErrorDlg",
        "FilesInUse",
    ):
        assert required in dialogs

    # Welcome dialog: Desktop shortcut checkbox + install path + Install/Cancel.
    welcome = dialogs["WelcomeDlg"]
    shortcut_cb = welcome.find("w:Control[@Id='DesktopShortcutCheckBox']", ns)
    assert shortcut_cb is not None
    assert shortcut_cb.attrib.get("Type") == "CheckBox"
    assert shortcut_cb.attrib.get("Property") == "INSTALLDESKTOPSHORTCUT"
    assert shortcut_cb.attrib.get("CheckBoxValue") == "1"
    location_text = welcome.find("w:Control[@Id='LocationPath']", ns)
    assert location_text is not None
    assert "[INSTALLFOLDER]" in location_text.attrib.get("Text", "")
    assert welcome.find("w:Control[@Id='Install']", ns) is not None
    assert welcome.find("w:Control[@Id='Cancel']", ns) is not None

    # Progress dialog: modeless with progress bar and action text subscriptions.
    progress = dialogs["ProgressDlg"]
    assert progress.attrib.get("Modeless") == "yes"
    progress_bar = progress.find("w:Control[@Id='ProgressBar']", ns)
    assert progress_bar is not None
    assert progress_bar.find("w:Subscribe[@Event='SetProgress']", ns) is not None
    action_text = progress.find("w:Control[@Id='ActionText']", ns)
    assert action_text is not None
    assert action_text.find("w:Subscribe[@Event='ActionText']", ns) is not None

    # Exit dialog: Launch checkbox hidden when Installed; Finish triggers DoAction.
    exit_dlg = dialogs["ExitDlg"]
    launch_cb = exit_dlg.find("w:Control[@Id='LaunchCheckBox']", ns)
    assert launch_cb is not None
    assert launch_cb.attrib.get("Type") == "CheckBox"
    assert launch_cb.attrib.get("Property") == "LAUNCHAPPLICATION"
    assert launch_cb.attrib.get("ShowCondition") == "NOT Installed"
    assert launch_cb.attrib.get("HideCondition") == "Installed"
    finish_btn = exit_dlg.find("w:Control[@Id='Finish']", ns)
    assert finish_btn is not None
    do_launch = finish_btn.find("w:Publish[@Event='DoAction'][@Value='LaunchApplication']", ns)
    assert do_launch is not None
    assert do_launch.attrib.get("Condition") == 'LAUNCHAPPLICATION = 1 AND NOT Installed AND REMOVE <> "ALL"'

    # Maintenance dialog: Repair and Uninstall confirmation flow.
    maint = dialogs["MaintenanceDlg"]
    repair_btn = maint.find("w:Control[@Id='Repair']", ns)
    assert repair_btn is not None
    assert repair_btn.find("w:Publish[@Event='Reinstall'][@Value='ALL']", ns) is not None
    assert repair_btn.find("w:Publish[@Event='ReinstallMode'][@Value='omus']", ns) is not None
    uninstall_btn = maint.find("w:Control[@Id='Uninstall']", ns)
    assert uninstall_btn is not None
    assert uninstall_btn.find("w:Publish[@Event='NewDialog'][@Value='VerifyRemoveDlg']", ns) is not None
    verify_remove = dialogs["VerifyRemoveDlg"]
    remove_btn = verify_remove.find("w:Control[@Id='Remove']", ns)
    assert remove_btn is not None
    assert remove_btn.find("w:Publish[@Event='Remove'][@Value='ALL']", ns) is not None

    # Error dialog & UI sequence exit hooks.
    error_prop = ui.find("w:Property[@Id='ErrorDialog']", ns)
    assert error_prop is not None
    assert error_prop.attrib.get("Value") == "ErrorDlg"
    assert dialogs["ErrorDlg"].attrib.get("ErrorDialog") == "yes"

    ui_seq = ui.find("w:InstallUISequence", ns)
    assert ui_seq is not None
    assert ui_seq.find("w:Show[@Dialog='ExitDlg'][@OnExit='success']", ns) is not None
    assert ui_seq.find("w:Show[@Dialog='UserExitDlg'][@OnExit='cancel']", ns) is not None
    assert ui_seq.find("w:Show[@Dialog='FatalErrorDlg'][@OnExit='error']", ns) is not None
    assert ui_seq.find("w:Show[@Dialog='WelcomeDlg'][@Condition='NOT Installed']", ns) is not None
    assert ui_seq.find("w:Show[@Dialog='MaintenanceDlg']", ns) is not None
    assert ui_seq.find("w:Show[@Dialog='ProgressDlg'][@Before='ExecuteAction']", ns) is not None


def test_msi_persists_desktop_shortcut_preference_across_repair_and_upgrade() -> None:
    import xml.etree.ElementTree as ET

    root = ET.parse(Path(__file__).parents[2] / "installer" / "AudioForge.wxs").getroot()
    ns = {"w": "http://wixtoolset.org/schemas/v4/wxs"}

    # RegistrySearch reads the same HKCU DesktopShortcut DWORD written by the component.
    saved_prop = root.find(".//w:Property[@Id='SAVEDDESKTOPSHORTCUT']", ns)
    assert saved_prop is not None
    assert saved_prop.attrib.get("Secure") == "yes"
    reg_search = saved_prop.find("w:RegistrySearch", ns)
    assert reg_search is not None
    assert reg_search.attrib.get("Root") == "HKCU"
    assert reg_search.attrib.get("Key") == r"Software\FueledByRedBull\AudioForge"
    assert reg_search.attrib.get("Name") == "DesktopShortcut"
    assert reg_search.attrib.get("Type") == "raw"

    # Prompt flag prevents execute sequence from overwriting an interactive uncheck.
    prompted_prop = root.find(".//w:Property[@Id='DESKTOPSHORTCUTPROMPTED']", ns)
    assert prompted_prop is not None
    assert prompted_prop.attrib.get("Secure") == "yes"

    # SetProperty restores INSTALLDESKTOPSHORTCUT in both UI and silent execute
    # after AppSearch (before CostFinalize and WelcomeDlg), handling DWORD '#1'.
    set_desktop = root.find(".//w:SetProperty[@Id='INSTALLDESKTOPSHORTCUT']", ns)
    assert set_desktop is not None
    assert set_desktop.attrib.get("Value") == "1"
    assert set_desktop.attrib.get("Sequence") == "both"
    assert set_desktop.attrib.get("After") == "AppSearch"
    cond = set_desktop.attrib.get("Condition", "")
    assert "NOT DESKTOPSHORTCUTPROMPTED" in cond
    assert "NOT INSTALLDESKTOPSHORTCUT" in cond
    assert 'SAVEDDESKTOPSHORTCUT = "#1"' in cond

    # WelcomeDlg Install button marks DESKTOPSHORTCUTPROMPTED before closing.
    install_btn = root.find(
        ".//w:Dialog[@Id='WelcomeDlg']/w:Control[@Id='Install']", ns
    )
    assert install_btn is not None
    pub_prompt = install_btn.find("w:Publish[@Property='DESKTOPSHORTCUTPROMPTED']", ns)
    assert pub_prompt is not None
    assert pub_prompt.attrib.get("Value") == "1"
