import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hpsec_config import ConfigManager


class LocalSettings(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.common = self.root / "hpsec_config.json"
        self.local = self.root / "hpsec_local.json"
        self.common.write_text('{"quality":{"r2_valid":0.987}}',encoding="utf8")

    def test_isolation(self):
        original = self.common.read_bytes()
        cfg = ConfigManager(self.root)
        fingerprint = cfg.compute_config_fingerprint()
        self.assertFalse(self.local.exists())
        cfg.set("paths","data_folders",["lab"])
        cfg.set("paths","registry_folder","reg")
        cfg.set("paths","maintenance_excel","book")
        self.assertTrue(cfg.save())
        self.assertEqual(self.common.read_bytes(),original)
        before = self.local.read_bytes()
        self.assertNotIn("quality",json.loads(before))
        cfg.reload()
        self.assertEqual(cfg.compute_config_fingerprint(),fingerprint)
        self.assertEqual(cfg.get("paths","data_folders"),["lab"])
        cfg.set("quality","r2_valid",0.9)
        self.assertTrue(cfg.save())
        self.assertEqual(self.local.read_bytes(),before)
        self.assertNotIn("paths",json.loads(self.common.read_bytes()))
        self.assertNotEqual(ConfigManager(self.root).compute_config_fingerprint(),fingerprint)

    def test_legacy_and_import(self):
        self.common.write_text('{"paths":{"data_folder":"old"},"quality":{"r2_valid":0.987}}')
        cfg = ConfigManager(self.root)
        self.assertEqual(cfg.get("paths","data_folders"),["old"])
        self.assertFalse(self.local.exists())
        self.assertTrue(cfg.save())
        self.assertTrue(self.local.exists())
        self.assertNotIn("paths",json.loads(self.common.read_bytes()))
        other = self.root / "other.json"
        self.assertTrue(cfg.export_config(other))
        self.assertNotIn("paths",json.loads(other.read_bytes()))
        other.write_text('{"paths":{"data_folders":["foreign"]}}')
        self.assertTrue(cfg.import_config(other))
        cfg.reset_to_defaults()
        self.assertEqual(ConfigManager(self.root).get("paths","data_folders"),["old"])

    def test_local_cannot_override_method(self):
        self.local.write_text('{"quality":{"r2_valid":0},"paths":{"registry_folder":"lab"}}')
        cfg = ConfigManager(self.root)
        self.assertEqual(cfg.get("quality","r2_valid"),0.987)
        self.assertEqual(cfg.get("paths","registry_folder"),"lab")

    def test_read_only_lookup(self):
        import hpsec_config
        cfg = ConfigManager(self.root)
        dest = self.root / "missing"
        cfg.set("paths","registry_folder",str(dest))
        with patch.object(hpsec_config,"_config_manager",cfg):
            self.assertEqual(hpsec_config.get_registry_path(),str(dest))
        self.assertFalse(dest.exists())

    def test_failed_local_save(self):
        self.local.write_text('{"paths":{"registry_folder":"old"}}')
        cfg = ConfigManager(self.root)
        cfg.set("paths","registry_folder","new")
        with patch("os.replace",side_effect=PermissionError("locked")):
            with self.assertLogs("hpsec_config",level="ERROR"):
                self.assertFalse(cfg.save())
        self.assertEqual(ConfigManager(self.root).get("paths","registry_folder"),"old")

    def test_panel_saves_only_local(self):
        import os
        import shutil
        from types import SimpleNamespace
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication,QMessageBox
        from gui.widgets.config_panel import ConfigPanel
        import hpsec_config
        app=QApplication.instance() or QApplication([])
        shutil.copyfile(Path(hpsec_config.__file__).with_name("hpsec_config.json"),self.common)
        original=self.common.read_bytes()
        cfg=ConfigManager(self.root)
        fingerprint=cfg.compute_config_fingerprint()
        with patch.object(hpsec_config,"_config_manager",cfg), patch.object(QMessageBox,"information"):
            panel=ConfigPanel(SimpleNamespace(set_status=lambda *args:None))
            panel.data_folders_list.addItem("Dades de prova")
            panel.registry_dir_edit.setText("Registre")
            panel.maint_path_edit.setText("Manteniment.xlsx")
            panel._do_save()
            self.assertEqual(self.common.read_bytes(),original)
            cfg.reload()
            self.assertEqual(cfg.get("paths","registry_folder"),"Registre")
            self.assertEqual(cfg.get("paths","maintenance_excel"),"Manteniment.xlsx")
            self.assertEqual(cfg.get("paths","data_folders"),["Dades de prova"])
            panel.registry_dir_edit.clear()
            panel._do_save()
            cfg.reload()
            self.assertEqual(cfg.get("paths","registry_folder"),"")
            self.assertEqual(cfg.compute_config_fingerprint(),fingerprint)
            self.assertEqual(self.common.read_bytes(),original)
            panel.close()

    def test_bad_local_never_silently_switches_registry(self):
        self.local.write_text('{"paths":')
        with self.assertRaises(ValueError):
            ConfigManager(self.root)
        self.assertEqual(self.local.read_text(),'{"paths":')

    def test_calibration_modules_are_distributed(self):
        from gui.models.calibration_review import draft
        from gui.widgets.calibration_review import CalibrationReview
        self.assertTrue(callable(draft))
        self.assertTrue(callable(CalibrationReview))
