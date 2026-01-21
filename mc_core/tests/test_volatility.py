"""Tests for volatility models."""

import numpy as np
import pytest

from mc_core.volatility import ConstantVol, TermStructureVol


class TestConstantVol:
    """Tests for ConstantVol model."""

    def test_constant_vol_creation(self):
        """Test basic creation of ConstantVol."""
        vol = ConstantVol(0.2)
        assert vol.sigma == 0.2

    def test_constant_vol_negative_raises(self):
        """Test that negative volatility raises ValueError."""
        with pytest.raises(ValueError):
            ConstantVol(-0.1)

    def test_sigma_at(self):
        """Test sigma_at returns constant value."""
        vol = ConstantVol(0.25)
        assert vol.sigma_at(0.0) == 0.25
        assert vol.sigma_at(0.5) == 0.25
        assert vol.sigma_at(1.0) == 0.25

    def test_sigma_grid(self):
        """Test sigma_grid returns constant array."""
        vol = ConstantVol(0.3)
        t_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        sigma_grid = vol.sigma_grid(t_grid)

        assert sigma_grid.shape == t_grid.shape
        np.testing.assert_array_equal(sigma_grid, np.full(5, 0.3))

    def test_repr(self):
        """Test string representation."""
        vol = ConstantVol(0.2)
        assert "0.2" in repr(vol)


class TestTermStructureVol:
    """Tests for TermStructureVol model."""

    def test_term_structure_creation(self):
        """Test basic creation of TermStructureVol."""
        times = np.array([0.0, 0.5, 1.0])
        sigmas = np.array([0.15, 0.20, 0.25])
        vol = TermStructureVol(times, sigmas)

        np.testing.assert_array_equal(vol.times, times)
        np.testing.assert_array_equal(vol.sigmas, sigmas)

    def test_empty_arrays_raise(self):
        """Test that empty arrays raise ValueError."""
        with pytest.raises(ValueError):
            TermStructureVol(np.array([]), np.array([]))

    def test_mismatched_lengths_raise(self):
        """Test that mismatched array lengths raise ValueError."""
        with pytest.raises(ValueError):
            TermStructureVol(np.array([0.0, 0.5]), np.array([0.2]))

    def test_unsorted_times_raise(self):
        """Test that unsorted times raise ValueError."""
        with pytest.raises(ValueError):
            TermStructureVol(np.array([0.5, 0.0, 1.0]), np.array([0.2, 0.2, 0.2]))

    def test_negative_sigma_raises(self):
        """Test that negative volatility raises ValueError."""
        with pytest.raises(ValueError):
            TermStructureVol(np.array([0.0, 1.0]), np.array([0.2, -0.1]))

    def test_sigma_at_piecewise(self):
        """Test piecewise constant interpolation."""
        times = np.array([0.0, 0.5, 1.0])
        sigmas = np.array([0.15, 0.20, 0.25])
        vol = TermStructureVol(times, sigmas)

        assert vol.sigma_at(0.0) == 0.15
        assert vol.sigma_at(0.3) == 0.15
        assert vol.sigma_at(0.5) == 0.20
        assert vol.sigma_at(0.7) == 0.20
        assert vol.sigma_at(1.0) == 0.25

    def test_sigma_grid_interpolation(self):
        """Test sigma_grid with interpolation."""
        times = np.array([0.0, 0.5, 1.0])
        sigmas = np.array([0.15, 0.20, 0.25])
        vol = TermStructureVol(times, sigmas)

        t_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        expected = np.array([0.15, 0.15, 0.20, 0.20, 0.25])

        np.testing.assert_array_equal(vol.sigma_grid(t_grid), expected)
