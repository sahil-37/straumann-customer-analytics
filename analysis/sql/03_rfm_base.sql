-- Recency (days before the last date in the data), frequency (distinct orders), monetary (net value)
WITH last AS (SELECT MAX(order_date) AS d FROM orders)
SELECT customer_number,
       MAX(customer_group)                                         AS customer_group,
       CAST(julianday((SELECT d FROM last)) - julianday(MAX(order_date)) AS INTEGER) AS recency,
       COUNT(DISTINCT order_number)                                AS frequency,
       ROUND(SUM(net_value), 2)                                    AS monetary
FROM orders
GROUP BY customer_number;
