"""Native waveform grid lock and causal model front-end checks."""
import unittest
import numpy as np
import torch
from bat_internship.bat_audio_dataset import align_waveform, BatAudioDataset
from types import SimpleNamespace


class WaveformTests(unittest.TestCase):
    def test_silence_centering_preserves_native_features_and_gradients(self):
        from bat_internship.bat_audio_dataset import SilenceCenteredMelSpectrogram
        from deepSTRF.models.wav2spec import CausalMelSpectrogram
        for compression in ['log', 'log1p', 'none', 'cubic']:
            options = dict(audio_fs=200000, n_mels=8, hop_ms=1, win_ms=1,
                           f_min=0, f_max=100000, magnitude='power', compression=compression)
            native = CausalMelSpectrogram(**options)
            centered = SilenceCenteredMelSpectrogram(**options)
            silence = torch.zeros(1, 1, 600)
            torch.testing.assert_close(centered(silence), torch.zeros(1, 1, 8, 3))
            audio = torch.randn(1, 1, 600, requires_grad=True)
            expected = native(audio) - native(silence)
            torch.testing.assert_close(centered(audio), expected)
            actual_gradient, = torch.autograd.grad(centered(audio).sum(), audio)
            expected_gradient, = torch.autograd.grad(expected.sum(), audio)
            torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_padding_cropping_and_fractional_grid_rejection(self):
        x = np.arange(1, 81, dtype=float)
        a = align_waveform(x, 1000, [-32, 0, 32], dt_ms=32)
        np.testing.assert_array_equal(a[0, :64], 0)
        np.testing.assert_array_equal(a[0, 64:], x[:32])
        b = align_waveform(x, 1000, [0, 32], dt_ms=32, audio_offset_ms=-40)
        np.testing.assert_array_equal(b[0], x[8:72])
        with self.assertRaises(ValueError):
            align_waveform(x, 1000, [0, 32], dt_ms=32, audio_offset_ms=.5)
        with self.assertRaises(ValueError):
            align_waveform(x, 1001, [0, 32], dt_ms=32)

    def test_native_mel_onset_delay_and_no_future_leakage(self):
        fs = 200000
        x = np.sin(2*np.pi*40000*np.arange(6400)/fs)
        dataset = SimpleNamespace(F=32, dt=32, audio_fs=fs,
                                  spectrogram_hop_ms=1., spectrogram_window_ms=1.,
                                  center_spectrogram=True)
        frontend = BatAudioDataset.make_wav2spec(dataset)
        self.assertEqual((frontend.win, frontend.hop), (200, 200))
        a = align_waveform(x, fs, [-32, 0, 32, 64], dt_ms=32)
        y = frontend(a[None])
        self.assertEqual(tuple(y.shape), (1,1,32,128))
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y[..., list(range(64)) + list(range(96, 128))],
                                  torch.full_like(y[..., list(range(64)) + list(range(96, 128))], 0.))
        raw = BatAudioDataset.make_wav2spec(dataset, compression="none")(a[None])
        torch.testing.assert_close(y, raw.clamp_min(1e-4).log() - raw.new_tensor(1e-4).log())
        self.assertGreater(y[...,64:96].max(),0)
        delayed = align_waveform(x, fs, [-32,0,32,64], dt_ms=32, audio_offset_ms=32)
        torch.testing.assert_close(frontend(delayed[None])[...,96:128], y[...,64:96])
        altered = a.clone()
        altered[...,3*6400:] = 1
        torch.testing.assert_close(frontend(altered[None])[...,:96],y[...,:96])
