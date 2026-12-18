-- SKU (material) performance across the full period
SELECT material_number,
       MAX(PRH1)                      AS prh1,
       MAX(PRH4)                      AS prh4,
       COUNT(*)                       AS order_lines,
       COUNT(DISTINCT order_number)   AS orders,
       COUNT(DISTINCT customer_number) AS customers,
       ROUND(SUM(net_value), 2)       AS revenue,
       ROUND(SUM(CASE WHEN sales_channel = 'eShop' THEN net_value ELSE 0 END) / SUM(net_value), 4) AS eshop_share
FROM orders
GROUP BY material_number
ORDER BY revenue DESC;
