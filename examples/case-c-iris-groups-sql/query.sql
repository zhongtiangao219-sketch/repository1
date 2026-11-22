SELECT species, COUNT(*) AS n, ROUND(AVG(petal_length_cm), 3) AS mean_petal_length
FROM iris_measurements
GROUP BY species
ORDER BY mean_petal_length;
