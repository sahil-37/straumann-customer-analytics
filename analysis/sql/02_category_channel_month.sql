-- Product line x channel x month: volume, reach, value
SELECT substr(order_date, 1, 7)        AS month,
       sales_channel,
       PRH1                             AS prh1,
       COUNT(DISTINCT order_number)     AS orders,
       COUNT(DISTINCT customer_number)  AS customers,
       ROUND(SUM(net_value), 2)         AS revenue
FROM orders
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;
