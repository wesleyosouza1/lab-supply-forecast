import pytest

from supplies.metrics import bias, simulate_inventory, wmape


def test_wmape_and_bias():
    assert wmape([10, 30], [20, 20]) == pytest.approx(0.5)
    assert bias([10, 30], [20, 20]) == 0
    assert bias([10], [12]) == pytest.approx(0.2)


def test_inventory_uses_leftover_stock_and_records_shortage():
    stock, shortage = simulate_inventory([5, 12], [10, 10])
    assert stock.tolist() == [5, 0]
    assert shortage.tolist() == [0, 2]
