"""Golden questions: used by the evaluator and by the offline demo model."""

_REV = "SUM(oi.quantity * oi.unit_price)"
_J = "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id"

GOLDEN = [
    {"q": "How many customers are there?",
     "sql": "SELECT COUNT(*) AS customers FROM customers", "flawed": None},
    {"q": "What is the total revenue?",
     "sql": f"SELECT ROUND({_REV}, 2) AS revenue {_J} WHERE o.status = 'completed'",
     "flawed": f"SELECT ROUND({_REV}, 2) AS revenue {_J} WHERE o.state = 'completed'"},          # bad column
    {"q": "What are the top 3 product categories by revenue?",
     "sql": (f"SELECT p.category, ROUND({_REV}, 2) AS revenue {_J} "
             "JOIN products p ON p.product_id = oi.product_id WHERE o.status = 'completed' "
             "GROUP BY p.category ORDER BY revenue DESC, p.category LIMIT 3"),
     "flawed": (f"SELECT p.categroy, ROUND({_REV}, 2) AS revenue {_J} "
                "JOIN products p ON p.product_id = oi.product_id WHERE o.status = 'completed' "
                "GROUP BY p.categroy ORDER BY revenue DESC LIMIT 3")},                          # typo
    {"q": "How many orders were cancelled?",
     "sql": "SELECT COUNT(*) AS cancelled_orders FROM orders WHERE status = 'cancelled'", "flawed": None},
    {"q": "Which city has the most customers?",
     "sql": ("SELECT city, COUNT(*) AS customers FROM customers "
             "GROUP BY city ORDER BY customers DESC, city LIMIT 1"), "flawed": None},
    {"q": "What is the monthly revenue for 2026?",
     "sql": (f"SELECT strftime('%Y-%m', o.order_date) AS month, ROUND({_REV}, 2) AS revenue {_J} "
             "WHERE o.status = 'completed' AND strftime('%Y', o.order_date) = '2026' "
             "GROUP BY month ORDER BY month"),
     "flawed": (f"SELECT strftime('%Y-%m', o.order_date) AS month, ROUND({_REV}, 2) AS revenue {_J} "
                "WHERE o.status = 'complete' AND strftime('%Y', o.order_date) = '2026' "
                "GROUP BY month ORDER BY month")},                                              # no rows
    {"q": "What is the average order value?",
     "sql": (f"SELECT ROUND({_REV} * 1.0 / COUNT(DISTINCT o.order_id), 2) AS avg_order_value "
             f"{_J} WHERE o.status = 'completed'"), "flawed": None},
    {"q": "Who are the top 5 customers by revenue?",
     "sql": (f"SELECT c.name, ROUND({_REV}, 2) AS revenue FROM customers c "
             "JOIN orders o ON o.customer_id = c.customer_id "
             "JOIN order_items oi ON oi.order_id = o.order_id WHERE o.status = 'completed' "
             "GROUP BY c.customer_id, c.name ORDER BY revenue DESC, c.name, c.customer_id LIMIT 5"),
     "flawed": (f"SELECT c.name, ROUND({_REV}, 2) AS revenue FROM customers c "
                "JOIN orders o ON o.customer_id = c.customer_id "
                "JOIN order_items oi ON oi.order_id = o.order_id WHERE o.status = 'finished' "
                "GROUP BY c.customer_id, c.name ORDER BY revenue DESC LIMIT 5")},               # no rows
]
