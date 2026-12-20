import ast, types, unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
src = ast.parse((ROOT / 'studio.py').read_text(encoding='utf-8'))
cls = next(n for n in src.body if isinstance(n, ast.ClassDef) and n.name == 'Studio')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'begin_export')
warning = Mock()
folder = Mock(return_value='')
env = {'np': np, 'Path': Path, 'QMessageBox': types.SimpleNamespace(warning=warning), 'QFileDialog': types.SimpleNamespace(getExistingDirectory=folder)}
exec(compile(ast.Module(body=[method],type_ignores=[]),'studio.py','exec'), env)
class TestGuard(unittest.TestCase):
    def setUp(self):
        warning.reset_mock(); folder.reset_mock()
        self.s = Mock(export_worker=None, loaded=True, crop=(1,2,30,40), fluo_times=None, loaded_paths={'bf':'bf.avi'})
        self.s.active_sources_match.return_value = True
        self.s.sources_unchanged.return_value = (True,'')
        self.s.mapping = types.SimpleNamespace(valid=np.ones(600, bool))
        for w in ['log_verified','crop_verified','sync_verified','fluo_verified']:
            getattr(self.s,w).isChecked.return_value = True
    def run_guard(self, make_videos=True, publication=True, draft=False):
        env['begin_export'](self.s,make_videos,publication,draft)
    def test_missing_crop_confirmation(self):
        self.s.crop_verified.isChecked.return_value=False
        self.run_guard(); self.assertIn('XY領域と画像の向きを確認',warning.call_args.args[-1]); self.assertNotIn('開始・中盤',warning.call_args.args[-1]); self.s.tabs.setCurrentIndex.assert_called_once_with(3)
    def test_missing_sync_confirmation(self):
        self.s.sync_verified.isChecked.return_value=False
        self.run_guard(); self.assertIn('開始・中盤',warning.call_args.args[-1]); self.assertNotIn('XY領域と画像の向きを確認',warning.call_args.args[-1])
    def test_missing_crop(self):
        self.s.crop=None
        self.run_guard(); self.assertIn('XY領域が未指定',warning.call_args.args[-1]); self.s.tabs.setCurrentIndex.assert_called_once_with(2)
    def test_both_missing(self):
        self.s.crop_verified.isChecked.return_value=False; self.s.sync_verified.isChecked.return_value=False
        self.run_guard(); self.assertIn('開始・中盤',warning.call_args.args[-1]); self.assertIn('XY領域と画像の向きを確認',warning.call_args.args[-1])
    def test_all_checked_reaches_next_guard(self):
        self.run_guard(); self.assertEqual(warning.call_args.args[1], '蛍光時刻')
    def test_draft_does_not_require_sync_confirmation(self):
        self.s.sync_verified.isChecked.return_value=False
        self.run_guard(draft=True); self.assertEqual(warning.call_args.args[1], '蛍光時刻')
    def test_csv_only_no_image_checks(self):
        self.s.crop=None; self.s.crop_verified.isChecked.return_value=False; self.s.sync_verified.isChecked.return_value=False
        self.run_guard(make_videos=False,publication=False); warning.assert_not_called(); folder.assert_called_once()
    def test_log_guard_unchanged(self):
        self.s.log_verified.isChecked.return_value=False
        self.run_guard(); self.assertEqual(warning.call_args.args[1],'時間軸の確認')
    def test_one_crop_checkbox_in_save_tab(self):
        def added_in(name,attr):
            f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
            return sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='addWidget' and len(n.args)==1 and isinstance(n.args[0],ast.Attribute) and n.args[0].attr==attr for n in ast.walk(f))
        self.assertEqual(added_in('make_view_tab','crop_verified'),0)
        for attr in ['crop_verified','sync_verified','fluo_verified']:
            self.assertEqual(added_in('make_export_tab',attr),1)
if __name__=='__main__': unittest.main(verbosity=2)
